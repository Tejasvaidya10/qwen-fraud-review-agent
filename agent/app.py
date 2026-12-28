"""The review service. Recommends only: nothing here can capture or cancel a payment.

    python -m agent.app --cases data/validation.jsonl --model-version NAME --dataset-version NAME
"""

import argparse
import asyncio
from contextlib import asynccontextmanager
from dataclasses import replace
from typing import Annotated

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, StringConstraints
from starlette.middleware.trustedhost import TrustedHostMiddleware

from agent.common import Config, Versions, load_config, log_to
from agent.loop import review
from agent.model import ModelClient, ModelError
from agent.tools import load_cases


class ReviewRequest(BaseModel):
    """Only a case ID. The amount and other details come from the case store, never from the caller."""

    model_config = ConfigDict(extra="forbid", strict=True)
    case_id: Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9._:-]{1,64}$")]


class ReviewResponse(BaseModel):
    review_id: str
    service: dict
    status: str
    recommendation: dict | None  # null unless every check passed
    needs_human_review: bool
    problems: list[str]
    tool_calls: list[dict]
    latency_ms: float


def create_app(cases: dict, model, config: Config, versions: Versions) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app):
        yield
        await model.close()

    app = FastAPI(title="Fraud review agent (simulated cases)", lifespan=lifespan)
    # Stops a web page open on the same machine from reaching the service under its own host name.
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])
    busy = asyncio.Lock()  # the model server handles one case at a time

    @app.post("/reviews")
    async def create_review(request: ReviewRequest) -> ReviewResponse:
        case = cases.get(request.case_id)
        if case is None:
            raise HTTPException(404, "No such case")
        if busy.locked():
            raise HTTPException(503, "Another review is running", headers={"Retry-After": "30"})
        async with busy:
            result = await review(case, model, config, versions)
        recommendation = result.recommendation if result.usable else None
        return ReviewResponse(
            review_id=result.review_id, service=result.service, status=result.status,
            recommendation=recommendation,
            needs_human_review=recommendation is None or recommendation["decision"] == "escalate",
            problems=result.problems, tool_calls=result.tool_calls, latency_ms=result.latency_ms)

    @app.get("/health")
    async def health():
        try:
            served = await model.served_model()
        except ModelError as e:
            raise HTTPException(503, "The model server is not ready") from e
        return {"status": "ok", "served_model": served, "model_version": versions.model_version,
                "dataset_version": versions.dataset_version, "policy_version": versions.policy_version,
                "config_version": config.version, "cases": len(cases)}

    return app


def add_model_options(parser):
    parser.add_argument("--model-version", required=True, help="the checkpoint being served, as in the release manifest")
    parser.add_argument("--dataset-version", required=True)
    parser.add_argument("--server", default="http://127.0.0.1:8000", help="the vLLM server")


def setup(args):
    config = load_config()
    if getattr(args, "without_record_facts", False):
        config = replace(config, version=f"{config.version}-without-record-facts", record_facts=False)
    if (lookups := getattr(args, "lookups", config.lookups)) != config.lookups:
        config = replace(config, version=f"{config.version}-{lookups}", lookups=lookups)
    versions = Versions(args.model_version, args.dataset_version, config.policy_version)
    model = ModelClient(args.server, timeout_s=config.model_timeout_s, max_tokens=config.max_reply_tokens,
                        record_facts=config.record_facts)
    return config, versions, model


def main():
    import uvicorn

    parser = argparse.ArgumentParser(description="Run the fraud review service on this machine.")
    parser.add_argument("--cases", nargs="+", required=True, help="case files (JSON Lines)")
    parser.add_argument("--port", type=int, default=8080)
    add_model_options(parser)
    args = parser.parse_args()
    log_to()
    config, versions, model = setup(args)
    uvicorn.run(create_app(load_cases(*args.cases), model, config, versions), host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
