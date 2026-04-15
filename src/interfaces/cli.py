"""
cli.py - Rich interactive CLI.

On startup, if no index exists, asks the user to provide file paths.
Supports commands: exit, quit, help, reindex, topk, upload.
"""

import logging
import sys
from pathlib import Path
from typing import List

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.prompt import Prompt
from rich import box

from src.config import config
from src.data_pipeline import ingestion
from src.data_pipeline import chunking
from src.data_pipeline import embeddings as emb_module
from src.data_pipeline import vectorstore as vs_module
from src.qa_pipeline import retrieval as ret_module
from src.qa_pipeline import generation as gen_module

logger = logging.getLogger(__name__)
console = Console()

BANNER = """
╔══════════════════════════════════════════════════╗
║          RAG Document Q&A System  v2.0           ║
║   Gemini Embeddings  •  FAISS  •  Gemini LLM     ║
╚══════════════════════════════════════════════════╝
Commands: [bold cyan]exit[/bold cyan]  [bold cyan]quit[/bold cyan]  [bold cyan]help[/bold cyan]  [bold cyan]upload[/bold cyan]  [bold cyan]topk <N>[/bold cyan]
"""


def _index_files(file_paths: List[Path], index_name: str = "default"):
    """Shared helper: ingest → chunk → embed → save."""
    file_list = []
    for p in file_paths:
        if not p.exists():
            console.print(f"[red]Not found: {p}[/red]")
            continue
        if p.suffix.lower() not in ingestion.SUPPORTED_EXTENSIONS:
            console.print(f"[yellow]Skipping unsupported type: {p.name}[/yellow]")
            continue
        file_list.append((p.name, p.read_bytes()))

    if not file_list:
        console.print("[red]No valid files to index.[/red]")
        return None

    with console.status("[cyan]Ingesting & indexing …[/cyan]"):
        docs   = ingestion.load_from_uploads(file_list)
        chunks = chunking.split_documents(docs)
        embed  = emb_module.get_embedding_model()
        vs     = vs_module.build_and_save_index(chunks, embed, index_name)

    console.print(f"[green]✓ Indexed {len(file_list)} file(s), {len(chunks)} chunk(s).[/green]")
    return vs


def _prompt_for_files() -> List[Path]:
    """Ask the user to paste file paths until they type 'done'."""
    console.print(
        Panel(
            "Enter the [bold]full path[/bold] to each document you want to index.\n"
            "Supported: [cyan].txt  .pdf  .docx[/cyan]\n"
            "Type [bold]done[/bold] when finished.",
            title="📂 Load Documents",
            border_style="blue",
        )
    )
    paths: List[Path] = []
    while True:
        raw = Prompt.ask("[blue]File path[/blue] (or [bold]done[/bold])").strip()
        if raw.lower() == "done":
            break
        if not raw:
            continue
        p = Path(raw)
        if not p.exists():
            console.print(f"[red]File not found: {p}[/red]")
        elif p.suffix.lower() not in ingestion.SUPPORTED_EXTENSIONS:
            console.print(f"[yellow]Unsupported: {p.suffix}[/yellow]")
        else:
            paths.append(p)
            console.print(f"  [green]+ {p.name}[/green]")
    return paths


def _print_result(result):
    console.print(
        Panel(result.answer, title="[bold green]Answer[/bold green]",
              border_style="green", expand=True)
    )
    table = Table(title="Source Chunks", box=box.ROUNDED, show_lines=True, expand=True)
    table.add_column("#",       style="bold",    width=3)
    table.add_column("File",    style="cyan")
    table.add_column("Chunk",   style="magenta", justify="center")
    table.add_column("Score",   style="yellow",  justify="right")
    table.add_column("Preview", style="white")
    for i, (doc, score) in enumerate(result.source_chunks, 1):
        m = doc.metadata
        table.add_row(
            str(i),
            m.get("filename", "?"),
            f"{m.get('chunk_index','?')}/{m.get('total_chunks','?')}",
            f"{score:.4f}",
            doc.page_content[:100].replace("\n", " ") + "…",
        )
    console.print(table)


def interactive_loop() -> None:
    config.validate_keys()
    console.print(BANNER)

    top_k      = config.TOP_K
    index_name = "default"
    vectorstore = None
    llm         = None

    # ── Bootstrap: load or build index ───────────────────────────────────────
    if vs_module.index_exists(index_name):
        with console.status("Loading existing index …"):
            embed       = emb_module.get_embedding_model()
            vectorstore = vs_module.load_index(embed, index_name)
        console.print("[green]✓ Existing index loaded.[/green]")

        # Show what was indexed
        saved = config.VECTORSTORE_DIR / index_name / "filenames.txt"
        if saved.exists():
            names = saved.read_text().strip().split("\n")
            console.print(f"  Indexed files: {', '.join(names)}")
    else:
        console.print("[yellow]No index found. Let's load your documents.[/yellow]")
        paths = _prompt_for_files()
        if not paths:
            console.print("[red]No files provided. Exiting.[/red]")
            sys.exit(0)
        vectorstore = _index_files(paths, index_name)
        if vectorstore is None:
            sys.exit(1)
        # Save filenames for display next time
        _save_filenames([p.name for p in paths], index_name)

    console.print(f"\n[dim]top_k={top_k}  |  type [bold]help[/bold] for commands[/dim]\n")

    # ── Main loop ─────────────────────────────────────────────────────────────
    while True:
        try:
            user_input = Prompt.ask("[bold blue]You[/bold blue]").strip()
        except (KeyboardInterrupt, EOFError):
            console.print("\n[dim]Goodbye![/dim]")
            sys.exit(0)

        if not user_input:
            continue
        cmd = user_input.lower()

        if cmd in ("exit", "quit"):
            console.print("[dim]Goodbye![/dim]")
            sys.exit(0)

        elif cmd == "help":
            console.print(
                Panel(
                    "[cyan]exit / quit[/cyan]  — Exit\n"
                    "[cyan]upload[/cyan]       — Load new documents and rebuild index\n"
                    "[cyan]topk <N>[/cyan]     — Change retrieved chunks (e.g. topk 3)\n"
                    "[cyan]help[/cyan]         — This message\n\n"
                    "Anything else is treated as a question.",
                    title="Help", border_style="blue"
                )
            )

        elif cmd == "upload":
            paths = _prompt_for_files()
            if paths:
                vectorstore = _index_files(paths, index_name)
                _save_filenames([p.name for p in paths], index_name)
                llm = None  # reset

        elif cmd.startswith("topk "):
            try:
                top_k = int(cmd.split()[1])
                console.print(f"[green]top_k → {top_k}[/green]")
            except (ValueError, IndexError):
                console.print("[red]Usage: topk <integer>[/red]")

        else:
            if vectorstore is None:
                console.print("[red]No index loaded. Use 'upload' to add documents.[/red]")
                continue
            with console.status("[bold cyan]Thinking …[/bold cyan]"):
                try:
                    if llm is None:
                        llm = gen_module.get_llm()
                    chunks = ret_module.retrieve_chunks(user_input, vectorstore, top_k)
                    result = gen_module.generate_answer(user_input, chunks, llm=llm)
                    _print_result(result)
                except Exception as exc:
                    console.print(f"[red]Error: {exc}[/red]")
                    logger.exception("Query error")


def _save_filenames(names: List[str], index_name: str) -> None:
    path = config.VECTORSTORE_DIR / index_name / "filenames.txt"
    path.write_text("\n".join(names))
