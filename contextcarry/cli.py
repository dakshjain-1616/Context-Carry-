"""Click CLI for ContextCarry."""

import os
import subprocess
import sys
import webbrowser
from pathlib import Path

import click
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from contextcarry.daemon import DaemonManager
from contextcarry.graph.db import GraphDB
from contextcarry.graph.query import GraphQuery
from contextcarry.briefer.generator import BriefGenerator
from contextcarry.briefer.injector import BriefInjector


console = Console()


def get_current_project() -> str:
    """Get the current project path."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            capture_output=True,
            text=True,
            timeout=5
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except Exception:
        pass
    return os.getcwd()


@click.group()
@click.version_option(version="0.1.0", prog_name="contextcarry")
def main():
    """ContextCarry - Persistent project knowledge graph from AI coding sessions."""
    pass


@main.command()
@click.option('--port', '-p', default=7862, help='Port for proxy server')
@click.option('--foreground', '-f', is_flag=True, help='Run in foreground (not daemon)')
def start(port: int, foreground: bool):
    """Start the ContextCarry daemon."""
    daemon = DaemonManager(port=port)
    
    if foreground:
        console.print("[yellow]Starting in foreground mode...[/yellow]")
        console.print(f"[green]Proxy server: http://localhost:{port}[/green]")
        console.print(f"[green]UI server: http://localhost:{port + 1}[/green]")
        
        # Run directly
        from contextcarry.proxy.server import create_app
        import uvicorn
        
        app = create_app()
        uvicorn.run(app, host="0.0.0.0", port=port)
    else:
        result = daemon.start()
        
        if result["success"]:
            console.print(Panel.fit(
                f"[green]✓[/green] {result['message']}\n\n"
                f"[cyan]Proxy URL:[/cyan] {result.get('proxy_url', 'N/A')}\n"
                f"[cyan]UI URL:[/cyan] http://localhost:{port + 1}\n\n"
                f"[yellow]Export these in your shell:[/yellow]\n"
                f"{result.get('export_commands', {}).get('all', '')}",
                title="ContextCarry Daemon Started",
                border_style="green"
            ))
        else:
            console.print(Panel.fit(
                f"[red]✗[/red] {result['message']}",
                title="Failed to Start Daemon",
                border_style="red"
            ))


@main.command()
def stop():
    """Stop the ContextCarry daemon."""
    daemon = DaemonManager()
    result = daemon.stop()
    
    if result["success"]:
        console.print(f"[green]✓[/green] {result['message']}")
    else:
        console.print(f"[red]✗[/red] {result['message']}")


@main.command()
def status():
    """Show daemon status."""
    daemon = DaemonManager()
    result = daemon.status()
    
    if result["running"]:
        console.print(Panel.fit(
            f"[green]● Running[/green]\n\n"
            f"PID: {result['pid']}\n"
            f"Proxy: {result.get('proxy_url', 'N/A')}\n"
            f"UI: {result.get('ui_url', 'N/A')}",
            title="ContextCarry Status",
            border_style="green"
        ))
        
        # Show stats
        db = GraphDB()
        stats = db.get_stats()
        
        table = Table(title="Knowledge Graph Stats")
        table.add_column("Metric", style="cyan")
        table.add_column("Count", style="magenta")
        
        table.add_row("Active Nodes", str(stats.get('nodes', 0)))
        table.add_row("Sessions", str(stats.get('sessions', 0)))
        table.add_row("Edges", str(stats.get('edges', 0)))
        
        if stats.get('by_type'):
            for node_type, count in stats['by_type'].items():
                table.add_row(f"  {node_type.title()}", str(count))
        
        console.print(table)
    else:
        console.print(Panel.fit(
            f"[red]● Stopped[/red]\n\n{result['message']}",
            title="ContextCarry Status",
            border_style="red"
        ))


@main.command()
@click.option('--file', '-f', multiple=True, help='Specific files to focus on')
@click.option('--tool', '-t', default='claude', type=click.Choice(['claude', 'cursor', 'gemini']))
def brief(file: tuple, tool: str):
    """Show the context brief that would be injected now."""
    project_path = get_current_project()
    current_files = list(file) if file else None
    
    db = GraphDB()
    injector = BriefInjector(db)
    
    preview = injector.get_injection_preview(
        project_path=project_path,
        current_files=current_files,
        target_tool=tool
    )
    
    if preview["would_inject"]:
        console.print(Panel.fit(
            preview["brief"],
            title=f"[ContextCarry] Context Brief ({tool})",
            border_style="blue"
        ))
        
        console.print(f"\n[dim]Nodes found: {preview['nodes_found']}[/dim]")
        console.print(f"[dim]Estimated tokens: {preview['estimated_tokens']}[/dim]")
    else:
        console.print(f"[yellow]{preview['reason']}[/yellow]")


@main.command()
@click.argument('query_text')
@click.option('--limit', '-n', default=10, help='Maximum number of results')
def query(query_text: str, limit: int):
    """Semantic search of the knowledge graph."""
    project_path = get_current_project()
    
    db = GraphDB()
    graph_query = GraphQuery(db)
    
    results = graph_query.relevant_for(
        project_path=project_path,
        query_text=query_text,
        max_results=limit
    )
    
    if not results:
        console.print("[yellow]No matching nodes found.[/yellow]")
        return
    
    table = Table(title=f"Search Results for '{query_text}'")
    table.add_column("Type", style="cyan", no_wrap=True)
    table.add_column("Content", style="white")
    table.add_column("Score", style="green", justify="right")
    table.add_column("Files", style="dim")
    
    for scored in results:
        node = scored.node
        files = ", ".join(node.related_files[:3]) if node.related_files else "-"
        
        table.add_row(
            node.node_type,
            node.content[:80] + "..." if len(node.content) > 80 else node.content,
            f"{scored.final_score:.2f}",
            files
        )
    
    console.print(table)


@main.command()
@click.option('--limit', '-n', default=20, help='Maximum number of sessions to show')
def sessions(limit: int):
    """List all captured sessions for current project."""
    project_path = get_current_project()
    
    db = GraphDB()
    sessions_list = db.get_sessions(project_path=project_path, limit=limit)
    
    if not sessions_list:
        console.print("[yellow]No sessions found for this project.[/yellow]")
        return
    
    table = Table(title="Captured Sessions")
    table.add_column("Session ID", style="dim", no_wrap=True)
    table.add_column("Tool", style="cyan")
    table.add_column("Turns", style="magenta", justify="right")
    table.add_column("Timestamp", style="green")
    table.add_column("Files", style="white")
    
    for session in sessions_list:
        files_str = ", ".join(session.files_changed[:3]) if session.files_changed else "-"
        
        table.add_row(
            session.session_id[:8] + "...",
            session.tool_name,
            str(session.turn_count),
            session.timestamp.strftime("%Y-%m-%d %H:%M"),
            files_str
        )
    
    console.print(table)


@main.command()
@click.option('--port', '-p', default=7863, help='UI server port')
def graph(port: int):
    """Open graph browser in default browser."""
    url = f"http://localhost:{port}"
    
    console.print(f"[green]Opening graph browser at {url}...[/green]")
    
    try:
        webbrowser.open(url)
    except Exception as e:
        console.print(f"[yellow]Could not open browser: {e}[/yellow]")
        console.print(f"[cyan]Please open manually: {url}[/cyan]")


@main.command()
@click.option('--format', '-f', 'fmt', default='markdown', type=click.Choice(['markdown', 'json']))
@click.option('--output', '-o', help='Output file path')
def export(fmt: str, output: str):
    """Export full knowledge graph."""
    project_path = get_current_project()
    
    db = GraphDB()
    nodes = db.get_nodes(project_path=project_path, status="active")
    
    if not nodes:
        console.print("[yellow]No nodes to export.[/yellow]")
        return
    
    if fmt == 'markdown':
        content = _export_markdown(nodes)
    else:
        import json
        content = json.dumps([{
            "id": n.node_id,
            "type": n.node_type,
            "content": n.content,
            "files": n.related_files,
            "timestamp": n.timestamp.isoformat(),
            "confidence": n.confidence
        } for n in nodes], indent=2)
    
    if output:
        Path(output).write_text(content)
        console.print(f"[green]✓[/green] Exported to {output}")
    else:
        console.print(content)


def _export_markdown(nodes: list) -> str:
    """Export nodes as markdown."""
    lines = ["# ContextCarry Knowledge Graph Export\n"]
    
    # Group by type
    by_type = {}
    for node in nodes:
        by_type.setdefault(node.node_type, []).append(node)
    
    for node_type, type_nodes in sorted(by_type.items()):
        lines.append(f"\n## {node_type.title()}s\n")
        
        for node in sorted(type_nodes, key=lambda n: n.timestamp, reverse=True):
            lines.append(f"\n### {node.content[:60]}...\n")
            lines.append(f"- **ID:** `{node.node_id}`")
            lines.append(f"- **Confidence:** {node.confidence}")
            lines.append(f"- **Timestamp:** {node.timestamp.strftime('%Y-%m-%d %H:%M')}")
            if node.related_files:
                lines.append(f"- **Files:** {', '.join(node.related_files)}")
            lines.append("")
    
    return "\n".join(lines)


@main.command()
@click.option('--node', '-n', help='Node ID to mark as superseded')
@click.option('--older-than', '-d', help='Archive nodes older than N days')
def forget(node: str, older_than: str):
    """Mark nodes as superseded or archive old nodes."""
    db = GraphDB()
    
    if node:
        success = db.update_status(node, "superseded")
        if success:
            console.print(f"[green]✓[/green] Node {node[:8]}... marked as superseded")
        else:
            console.print(f"[red]✗[/red] Node not found")
    
    elif older_than:
        try:
            days = int(older_than.replace('d', ''))
            count = db.archive_old_nodes(days)
            console.print(f"[green]✓[/green] Archived {count} nodes older than {days} days")
        except ValueError:
            console.print("[red]Invalid days format. Use: 30d or just 30[/red]")
    else:
        console.print("[yellow]Use --node ID or --older-than DAYS[/yellow]")


@main.command()
def logs():
    """Show recent daemon logs."""
    daemon = DaemonManager()
    log_content = daemon.get_logs(lines=50)
    console.print(Panel(log_content, title="Daemon Logs", border_style="dim"))


if __name__ == '__main__':
    main()
