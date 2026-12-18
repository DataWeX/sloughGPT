"""
Self-loop router — approve Preagent ops (apply/train/rollback) that require
human sign-off. Approval also feeds corrected pairs into the training loop
(via data/feedback.jsonl → load_experience_pairs → ExperienceSampler →
SloughGPTTrainer). No fourth loop.

Contract:

    GET  /self-loop/ops        -> data: {ops: [op, ...]}
    POST /self-loop/ops/{id}/approve -> body {principal?, user_msg?,
                                              corrected_response?}
                                       -> data: {approved, op_id, trained?}

Preagent holds only read/evaluate/suggest/health/cater scopes. Write ops
(apply/train/rollback) sit pending until a human approves via this endpoint
or `grib self-loop approve <op-id>`.
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException, Path
from pydantic import BaseModel, Field
from schemas.common import success_response

from domain.cognition._internal.preagent.ops import registry
from domain.cognition._internal.preagent.train_feedback import write_corrected_pair

logger = logging.getLogger("slo.routers.self_loop")

router = APIRouter(prefix="/self-loop", tags=["self-loop"])


class ApproveBody(BaseModel):
    principal: str = "human"
    user_msg: str | None = Field(
        None, description="User turn that triggered the correction (for training feedback)"
    )
    corrected_response: str | None = Field(
        None, description="The assistant response that should have been given (for training feedback)"
    )


@router.get("/ops")
async def list_ops() -> dict:
    """List all pending self-loop ops, unapproved first."""
    ops = registry.list_pending()
    return success_response(
        data={
            "ops": [
                {
                    "op_id": op.op_id,
                    "op_type": op.op_type,
                    "module": op.module,
                    "diff": op.diff,
                    "rationale": op.rationale,
                    "created_at": op.created_at,
                    "approved": op.approved,
                    "approved_by": op.approved_by,
                    "approved_at": op.approved_at,
                }
                for op in ops
            ]
        }
    )


@router.post("/ops/{op_id}/approve")
async def approve_op(
    op_id: str = Path(..., description="Pending op id"),
    body: ApproveBody | None = None,
) -> dict:
    """Approve a pending self-loop op by id.

    After approval, `registry.execute("apply"|"train"|"rollback",
    principal=<human>, op_id=<op_id>)` will proceed.

    If ``user_msg`` and ``corrected_response`` are provided, they are written
    to ``data/feedback.jsonl`` and picked up by ``SloughGPTTrainer`` with
    ``data_path="experience"`` — the single training loop, no fourth loop.
    """
    principal = body.principal if body else "human"
    approved = registry.approve(op_id, principal)
    if not approved:
        raise HTTPException(status_code=404, detail=f"op not pending: {op_id}")

    trained = False
    if body and body.user_msg and body.corrected_response:
        write_corrected_pair(
            user_msg=body.user_msg,
            corrected_response=body.corrected_response,
            source_op_id=op_id,
            rating=5,
        )
        trained = True

    logger.info("self-loop: op %s approved by %s (trained=%s)", op_id, principal, trained)
    return success_response(
        data={"approved": True, "op_id": op_id, "approved_by": principal, "trained": trained}
    )
