"""Command-line interface for operating and inspecting the knowledge base pipeline."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Sequence

from .config import PipelineConfig
from .models import AttachmentInput, AttachmentKind, EvalCase, PipelineError
from .pipeline import KnowledgeBasePipeline
from .security import AuthContext, Role
from .tickets import ConversationTurn


def _load_eval_cases(path: Path | None) -> list[EvalCase]:
    if path is None or not path.exists():
        return []
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [EvalCase(**item) for item in raw]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kb-pipeline",
        description="Production knowledge-base update, security, and monitoring pipeline.",
    )
    parser.add_argument(
        "--workspace",
        type=Path,
        default=Path("./kb_data"),
        help="Pipeline workspace directory (default: ./kb_data)",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional JSON config file path",
    )
    parser.add_argument(
        "--eval-file",
        type=Path,
        default=None,
        help="Optional JSON golden evaluation cases file",
    )
    parser.add_argument("--user", default="cli-operator", help="Caller user ID")
    parser.add_argument(
        "--role",
        default=Role.OPERATOR.value,
        choices=[r.value for r in Role],
        help="Caller RBAC role",
    )
    parser.add_argument("--token", default=None, help="Optional auth token")

    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("update", help="Run incremental ingestion and quality tests")
    act = sub.add_parser("activate", help="Activate an approved update (maintenance window only)")
    act.add_argument("--version", default=None, help="Specific version ID to activate")
    rb = sub.add_parser("rollback", help="Roll back active version")
    rb.add_argument("--target", default=None, help="Target version ID")
    rb.add_argument("--reason", default="cli_manual_rollback", help="Rollback reason")
    sub.add_parser("tick", help="Run scheduled/retry updates, maintenance activation, and health check")
    sub.add_parser("health", help="Run health check on active knowledge base")
    sub.add_parser("metrics", help="Print telemetry metrics summary")
    sub.add_parser("status", help="Print full pipeline status")
    aud = sub.add_parser("audit", help="Print recent audit log events")
    aud.add_argument("--limit", type=int, default=50)
    q = sub.add_parser("query", help="Ask the chatbot a question")
    q.add_argument("text", help="Question text")

    an = sub.add_parser("analyze", help="Analyze a message with attached images/PDFs")
    an.add_argument("text", help="Customer message")
    an.add_argument(
        "--attach",
        action="append",
        default=[],
        help="Attachment as path or path:kind (screenshot|invoice|pdf|product_image|image)",
    )
    sub.add_parser("process-queue", help="Process queued background multimodal jobs")
    sub.add_parser("cleanup-uploads", help="Delete expired uploaded attachments")

    tk = sub.add_parser("create-ticket", help="Convert an unresolved message into a support ticket")
    tk.add_argument("text", help="Unresolved customer message")
    tk.add_argument("--customer-id", default="", help="Customer ID")
    tk.add_argument("--email", default=None, help="Customer contact email")
    sub.add_parser("evaluate-slas", help="Evaluate SLAs and route queued tickets")
    sub.add_parser("tickets", help="List support tickets")

    rg = sub.add_parser("rag-ask", help="Query the metadata-aware RAG assistant")
    rg.add_argument("text", help="Question text")
    rg.add_argument("--rag-dir", type=Path, default=None, help="Directory of RAG documents")
    rg.add_argument("--region", default=None, help="Target region (e.g., US, EU)")
    rg.add_argument("--product", default=None, help="Target product ID/name")
    rg.add_argument("--as-of", default=None, help="Explicit YYYY-MM-DD historical lookup date")

    sc = sub.add_parser("sentiment-chat", help="Analyze message sentiment, adjust tone, and route escalations")
    sc.add_argument("text", help="Customer message")
    sc.add_argument("--conv-id", default="conv-cli", help="Conversation ID")
    sc.add_argument("--customer-id", default="cust-cli", help="Customer ID")
    sub.add_parser("escalations", help="List recorded sentiment/risk escalations")

    ml = sub.add_parser("multilingual-chat", help="Multilingual session-aware chat")
    ml.add_argument("text", help="Customer message in any configured language")
    ml.add_argument("--customer-id", default="cust-cli", help="Customer ID")

    srv = sub.add_parser("serve", help="Start Rudra web UI, REST API, and SSE server")
    srv.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    srv.add_argument("--port", type=int, default=8080, help="Bind port (default: 8080)")
    srv.add_argument("--seed", action="store_true", help="Copy sample KB docs if workspace is empty")
    sub.add_parser("seed-demo", help="Copy sample knowledge base docs into workspace and index them")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.config is not None:
        config = PipelineConfig.from_json_file(args.config)
    else:
        config = PipelineConfig(workspace_dir=args.workspace)

    eval_cases = _load_eval_cases(args.eval_file)
    if args.command == "seed-demo":
        import shutil

        sample_ecom = Path(__file__).resolve().parent.parent / "samples" / "ecommerce_kb"
        sample_nullclass = Path(__file__).resolve().parent.parent / "samples" / "knowledge_base"
        config.source_dir.mkdir(parents=True, exist_ok=True)
        copied = []
        src_primary = sample_ecom if sample_ecom.exists() else sample_nullclass
        if src_primary.exists():
            for fp in sorted(src_primary.iterdir()):
                if fp.is_file():
                    dest = config.source_dir / fp.name
                    if not dest.exists():
                        shutil.copy2(fp, dest)
                        copied.append(fp.name)
        nullclass_dir = config.workspace_dir / "orgs" / "org-nullclass" / "source_docs"
        nullclass_dir.mkdir(parents=True, exist_ok=True)
        if sample_nullclass.exists():
            for fp in sorted(sample_nullclass.iterdir()):
                if fp.is_file() and not (nullclass_dir / fp.name).exists():
                    shutil.copy2(fp, nullclass_dir / fp.name)
        pipeline = KnowledgeBasePipeline(config=config, eval_cases=eval_cases)
        pipeline.commerce.seed_ecommerce_demo()
        auth = AuthContext(user_id=args.user, role=Role(args.role), token=args.token)
        out = pipeline.run_update(auth)
        print(json.dumps({"copied_samples": copied, "update_status": out.status}, indent=2))
        return 0

    if args.command == "serve":
        import shutil
        from .server import serve_forever

        if getattr(args, "seed", False):
            sample_ecom = Path(__file__).resolve().parent.parent / "samples" / "ecommerce_kb"
            sample_nullclass = Path(__file__).resolve().parent.parent / "samples" / "knowledge_base"
            config.source_dir.mkdir(parents=True, exist_ok=True)
            src_primary = sample_ecom if sample_ecom.exists() else sample_nullclass
            if src_primary.exists():
                for fp in sorted(src_primary.iterdir()):
                    if fp.is_file() and not (config.source_dir / fp.name).exists():
                        shutil.copy2(fp, config.source_dir / fp.name)
            nullclass_dir = config.workspace_dir / "orgs" / "org-nullclass" / "source_docs"
            nullclass_dir.mkdir(parents=True, exist_ok=True)
            if sample_nullclass.exists():
                for fp in sorted(sample_nullclass.iterdir()):
                    if fp.is_file() and not (nullclass_dir / fp.name).exists():
                        shutil.copy2(fp, nullclass_dir / fp.name)

        serve_forever(config, host=args.host, port=args.port, eval_cases=eval_cases)
        return 0

    pipeline = KnowledgeBasePipeline(config=config, eval_cases=eval_cases)
    auth = AuthContext(
        user_id=args.user,
        role=Role(args.role),
        token=args.token,
    )

    try:
        if args.command == "update":
            res = pipeline.run_update(auth)
            print(json.dumps(asdict(res), indent=2, default=str))
        elif args.command == "activate":
            res = pipeline.activate_version(auth, version_id=args.version)
            print(json.dumps(res.to_dict(), indent=2))
        elif args.command == "rollback":
            res = pipeline.rollback(auth, target_version_id=args.target, reason=args.reason)
            print(json.dumps(res.to_dict(), indent=2))
        elif args.command == "tick":
            res = pipeline.tick(auth)
            print(json.dumps(asdict(res), indent=2, default=str))
        elif args.command == "health":
            res = pipeline.run_health_check(auth)
            print(json.dumps(asdict(res), indent=2, default=str))
        elif args.command == "metrics":
            print(json.dumps(pipeline.get_metrics(auth), indent=2))
        elif args.command == "status":
            print(json.dumps(pipeline.get_status(auth), indent=2))
        elif args.command == "audit":
            print(json.dumps(pipeline.get_audit_events(auth, limit=args.limit), indent=2))
        elif args.command == "query":
            res = pipeline.query(args.text, auth=auth)
            print(json.dumps(asdict(res), indent=2))
        elif args.command == "analyze":
            atts: list[AttachmentInput] = []
            for spec in args.attach:
                if ":" in spec and not Path(spec).exists():
                    path_str, kind_str = spec.rsplit(":", 1)
                    kind = AttachmentKind(kind_str)
                else:
                    path_str = spec
                    kind = (
                        AttachmentKind.PDF
                        if Path(path_str).suffix.lower() == ".pdf"
                        else AttachmentKind.IMAGE
                    )
                p = Path(path_str)
                atts.append(
                    AttachmentInput(
                        filename=p.name,
                        content=p.read_bytes(),
                        kind=kind,
                    )
                )
            res = pipeline.analyze_request(args.text, attachments=atts, auth=auth)
            print(json.dumps(asdict(res), indent=2, default=str))
        elif args.command == "process-queue":
            res = pipeline.process_background_jobs(auth)
            print(json.dumps(res, indent=2, default=str))
        elif args.command == "cleanup-uploads":
            deleted = pipeline.cleanup_expired_uploads(auth)
            print(json.dumps({"deleted_uploads": deleted}, indent=2))
        elif args.command == "create-ticket":
            res = pipeline.convert_conversation_to_tickets(
                turns=[ConversationTurn(sender="customer", text=args.text)],
                customer_id=args.customer_id,
                contact_email=args.email,
                auth=auth,
            )
            print(json.dumps(asdict(res), indent=2, default=str))
        elif args.command == "evaluate-slas":
            res = pipeline.evaluate_ticket_slas(auth)
            print(json.dumps([asdict(t) for t in res], indent=2, default=str))
        elif args.command == "tickets":
            res = pipeline.list_tickets(auth)
            print(json.dumps([asdict(t) for t in res], indent=2, default=str))
        elif args.command == "rag-ask":
            rag_dir = args.rag_dir or config.source_dir
            pipeline.rag.load_directory(rag_dir)
            res = pipeline.ask_rag(
                args.text,
                auth=auth,
                region=args.region,
                product=args.product,
                as_of_date=args.as_of,
            )
            print(json.dumps(asdict(res), indent=2, default=str))
        elif args.command == "sentiment-chat":
            res = pipeline.chat_with_sentiment(
                conversation_id=args.conv_id,
                customer_id=args.customer_id,
                message=args.text,
                auth=auth,
            )
            print(json.dumps(asdict(res), indent=2, default=str))
        elif args.command == "escalations":
            res = pipeline.list_sentiment_escalations(auth)
            print(json.dumps([asdict(e) for e in res], indent=2, default=str))
        elif args.command == "multilingual-chat":
            res = pipeline.chat_multilingual(
                customer_id=args.customer_id,
                message=args.text,
                auth=auth,
            )
            print(json.dumps(asdict(res), indent=2, default=str))
    except PipelineError as exc:
        print(json.dumps({"error": type(exc).__name__, "message": str(exc)}, indent=2))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
