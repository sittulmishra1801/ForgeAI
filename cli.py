"""Interactive CLI runner for ForgeAI generated agents."""

from __future__ import annotations

import argparse
import sys

from app.services.factory_service import FactoryService


def main() -> int:
    parser = argparse.ArgumentParser(description="ForgeAI CLI — List or Chat with Generated Agents")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("list", help="List all stored ForgeAI projects")
    chat_p = sub.add_parser("chat", help="Start an interactive chat session with a generated agent")
    chat_p.add_argument("project_id", help="Project ID (from 'list')")

    args = parser.parse_args()
    svc = FactoryService()

    if args.command == "list":
        projects = svc.store.list_all()
        if not projects:
            print("No ForgeAI agents found yet.")
            return 0
        for p in projects:
            score = f"{p.final_report.final_score:.1%}" if p.final_report else "n/a"
            print(f"{p.project_id} | {p.name} | stage={p.stage.value} | score={score}")
        return 0

    if args.command == "chat":
        project = svc.store.get(args.project_id)
        if not project or not project.agent_definition:
            print(f"Error: generated agent not found for project '{args.project_id}'.", file=sys.stderr)
            return 1
        print(f"ForgeAI Chat Runner — {project.name} ({project.agent_definition.agent_id})")
        print("Type 'exit' or 'quit' to end.\n")
        while True:
            try:
                user_msg = input("You> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if user_msg.lower() in {"exit", "quit"}:
                break
            if not user_msg:
                continue
            resp = svc.chat(args.project_id, user_msg)
            print(f"\nAgent> {resp.answer}")
            if resp.citations:
                print(f"Citations: {', '.join(resp.citations)}")
            if resp.refused:
                print("[Refusal triggered: insufficient document grounding]")
            print()
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

