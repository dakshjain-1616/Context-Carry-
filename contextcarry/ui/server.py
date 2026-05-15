"""FastAPI UI server for graph browser."""

from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from contextcarry.graph.db import GraphDB
from contextcarry.graph.query import GraphQuery


# Global database instance
db: GraphDB | None = None
query_engine: GraphQuery | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application lifespan."""
    global db, query_engine
    
    db = GraphDB()
    query_engine = GraphQuery(db)
    
    yield
    
    # Cleanup if needed
    pass


def create_ui_app() -> FastAPI:
    """Create and configure the UI FastAPI application.
    
    Returns:
        Configured FastAPI app
    """
    app = FastAPI(
        title="ContextCarry UI",
        description="Graph browser UI for ContextCarry",
        version="0.1.0",
        lifespan=lifespan
    )
    
    # Add CORS middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    
    # Get static directory path
    static_dir = Path(__file__).parent / "static"
    
    # Mount static files
    if static_dir.exists():
        app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")
    
    @app.get("/", response_class=HTMLResponse)
    async def root():
        """Serve the main UI page."""
        return get_index_html()
    
    @app.get("/api/nodes")
    async def get_nodes(
        project_path: Optional[str] = Query(None, description="Filter by project path"),
        node_type: Optional[str] = Query(None, description="Filter by node type"),
        status: str = Query("active", description="Filter by status"),
        limit: int = Query(100, description="Maximum number of results")
    ):
        """Get all nodes with optional filtering."""
        if db is None:
            return JSONResponse(
                status_code=503,
                content={"error": "Database not initialized"}
            )
        
        nodes = db.get_nodes(
            project_path=project_path,
            node_type=node_type,
            status=status,
            limit=limit
        )
        
        return {
            "nodes": [_node_to_dict(n) for n in nodes],
            "count": len(nodes)
        }
    
    @app.get("/api/nodes/{node_id}")
    async def get_node_detail(node_id: str):
        """Get full details for a specific node."""
        if db is None:
            return JSONResponse(
                status_code=503,
                content={"error": "Database not initialized"}
            )
        
        node = db.get_node(node_id)
        if node is None:
            return JSONResponse(
                status_code=404,
                content={"error": "Node not found"}
            )
        
        return _node_to_dict(node, include_embedding=False)
    
    @app.get("/api/search")
    async def search_nodes(
        q: str = Query(..., description="Search query"),
        project_path: Optional[str] = Query(None, description="Filter by project path"),
        limit: int = Query(10, description="Maximum number of results")
    ):
        """Semantic search for nodes."""
        if db is None or query_engine is None:
            return JSONResponse(
                status_code=503,
                content={"error": "Database not initialized"}
            )
        
        results = db.search_similar(
            query_text=q,
            project_path=project_path,
            limit=limit
        )
        
        return {
            "query": q,
            "results": [
                {
                    "node": _node_to_dict(node),
                    "similarity": round(score, 4)
                }
                for node, score in results
            ],
            "count": len(results)
        }
    
    @app.get("/api/sessions")
    async def get_sessions(
        project_path: Optional[str] = Query(None, description="Filter by project path"),
        limit: int = Query(50, description="Maximum number of results")
    ):
        """Get all captured sessions."""
        if db is None:
            return JSONResponse(
                status_code=503,
                content={"error": "Database not initialized"}
            )
        
        sessions = db.get_sessions(
            project_path=project_path,
            limit=limit
        )
        
        return {
            "sessions": [_session_to_dict(s) for s in sessions],
            "count": len(sessions)
        }
    
    @app.get("/api/stats")
    async def get_stats():
        """Get database statistics."""
        if db is None:
            return JSONResponse(
                status_code=503,
                content={"error": "Database not initialized"}
            )
        
        stats = db.get_stats()
        return stats
    
    @app.get("/api/relevant")
    async def get_relevant(
        project_path: str = Query(..., description="Project path"),
        files: Optional[str] = Query(None, description="Comma-separated file paths"),
        query_text: Optional[str] = Query(None, description="Query text for semantic search"),
        limit: int = Query(10, description="Maximum number of results")
    ):
        """Get nodes relevant to current context."""
        if db is None or query_engine is None:
            return JSONResponse(
                status_code=503,
                content={"error": "Database not initialized"}
            )
        
        current_files = files.split(",") if files else None
        
        results = query_engine.relevant_for(
            project_path=project_path,
            current_files=current_files,
            query_text=query_text,
            max_results=limit
        )
        
        return {
            "project_path": project_path,
            "results": [
                {
                    "node": _node_to_dict(scored.node),
                    "scores": {
                        "recency": round(scored.recency_score, 4),
                        "file_relevance": round(scored.file_relevance_score, 4),
                        "type_weight": round(scored.type_weight, 4),
                        "semantic": round(scored.semantic_score, 4),
                        "final": round(scored.final_score, 4)
                    }
                }
                for scored in results
            ],
            "count": len(results)
        }
    
    @app.post("/api/nodes/{node_id}/status")
    async def update_node_status(node_id: str, status: str):
        """Update node status."""
        if db is None:
            return JSONResponse(
                status_code=503,
                content={"error": "Database not initialized"}
            )
        
        success = db.update_status(node_id, status)
        if success:
            return {"success": True, "message": f"Node status updated to {status}"}
        else:
            return JSONResponse(
                status_code=404,
                content={"error": "Node not found"}
            )
    
    return app


def _node_to_dict(node, include_embedding: bool = False) -> dict:
    """Convert a Node to a dictionary."""
    result = {
        "node_id": node.node_id,
        "type": node.node_type,
        "content": node.content,
        "project_path": node.project_path,
        "related_files": node.related_files,
        "timestamp": node.timestamp.isoformat() if node.timestamp else None,
        "source_session_id": node.source_session_id,
        "source_tool": node.source_tool,
        "confidence": node.confidence,
        "status": node.status
    }
    
    if include_embedding and node.embedding:
        result["has_embedding"] = True
    
    return result


def _session_to_dict(session) -> dict:
    """Convert a SessionRecord to a dictionary."""
    return {
        "session_id": session.session_id,
        "project_path": session.project_path,
        "tool_name": session.tool_name,
        "turn_count": session.turn_count,
        "timestamp": session.timestamp.isoformat() if session.timestamp else None,
        "files_changed": session.files_changed
    }


def get_index_html() -> str:
    """Get the index HTML content."""
    return """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>ContextCarry - Knowledge Graph Browser</title>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }
        
        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Oxygen, Ubuntu, sans-serif;
            background: #f5f5f5;
            color: #333;
            line-height: 1.6;
        }
        
        .header {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 2rem;
            text-align: center;
        }
        
        .header h1 {
            font-size: 2rem;
            margin-bottom: 0.5rem;
        }
        
        .header p {
            opacity: 0.9;
        }
        
        .container {
            max-width: 1400px;
            margin: 0 auto;
            padding: 2rem;
        }
        
        .controls {
            background: white;
            padding: 1.5rem;
            border-radius: 8px;
            margin-bottom: 1.5rem;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }
        
        .controls-row {
            display: flex;
            gap: 1rem;
            flex-wrap: wrap;
            align-items: center;
        }
        
        .control-group {
            display: flex;
            flex-direction: column;
            gap: 0.25rem;
        }
        
        .control-group label {
            font-size: 0.875rem;
            color: #666;
            font-weight: 500;
        }
        
        input, select {
            padding: 0.5rem;
            border: 1px solid #ddd;
            border-radius: 4px;
            font-size: 0.875rem;
        }
        
        button {
            padding: 0.5rem 1rem;
            background: #667eea;
            color: white;
            border: none;
            border-radius: 4px;
            cursor: pointer;
            font-size: 0.875rem;
            transition: background 0.2s;
        }
        
        button:hover {
            background: #5a6fd6;
        }
        
        .stats {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 1rem;
            margin-bottom: 1.5rem;
        }
        
        .stat-card {
            background: white;
            padding: 1.5rem;
            border-radius: 8px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
            text-align: center;
        }
        
        .stat-card h3 {
            font-size: 2rem;
            color: #667eea;
            margin-bottom: 0.5rem;
        }
        
        .stat-card p {
            color: #666;
            font-size: 0.875rem;
        }
        
        .content {
            background: white;
            border-radius: 8px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
            overflow: hidden;
        }
        
        .tabs {
            display: flex;
            border-bottom: 1px solid #eee;
            background: #f9f9f9;
        }
        
        .tab {
            padding: 1rem 1.5rem;
            cursor: pointer;
            border: none;
            background: transparent;
            color: #666;
            font-weight: 500;
            border-bottom: 2px solid transparent;
            transition: all 0.2s;
        }
        
        .tab:hover {
            color: #667eea;
        }
        
        .tab.active {
            color: #667eea;
            border-bottom-color: #667eea;
            background: white;
        }
        
        .tab-content {
            display: none;
            padding: 1.5rem;
        }
        
        .tab-content.active {
            display: block;
        }
        
        table {
            width: 100%;
            border-collapse: collapse;
        }
        
        th, td {
            padding: 0.75rem;
            text-align: left;
            border-bottom: 1px solid #eee;
        }
        
        th {
            background: #f9f9f9;
            font-weight: 600;
            color: #666;
            font-size: 0.875rem;
            text-transform: uppercase;
            letter-spacing: 0.5px;
        }
        
        tr:hover {
            background: #f9f9f9;
        }
        
        .type-badge {
            display: inline-block;
            padding: 0.25rem 0.5rem;
            border-radius: 4px;
            font-size: 0.75rem;
            font-weight: 500;
            text-transform: uppercase;
        }
        
        .type-decision { background: #e3f2fd; color: #1976d2; }
        .type-discovery { background: #e8f5e9; color: #388e3c; }
        .type-mistake { background: #ffebee; color: #d32f2f; }
        .type-convention { background: #fff3e0; color: #f57c00; }
        .type-wip { background: #f3e5f5; color: #7b1fa2; }
        
        .confidence-high { color: #4caf50; }
        .confidence-medium { color: #ff9800; }
        .confidence-low { color: #9e9e9e; }
        
        .status-active { color: #4caf50; }
        .status-superseded { color: #9e9e9e; }
        .status-archived { color: #f44336; }
        
        .content-preview {
            max-width: 400px;
            overflow: hidden;
            text-overflow: ellipsis;
            white-space: nowrap;
        }
        
        .files-list {
            font-size: 0.75rem;
            color: #666;
        }
        
        .search-box {
            display: flex;
            gap: 0.5rem;
            margin-bottom: 1rem;
        }
        
        .search-box input {
            flex: 1;
        }
        
        .empty-state {
            text-align: center;
            padding: 3rem;
            color: #666;
        }
        
        .loading {
            text-align: center;
            padding: 2rem;
            color: #666;
        }
        
        .error {
            background: #ffebee;
            color: #d32f2f;
            padding: 1rem;
            border-radius: 4px;
            margin-bottom: 1rem;
        }
        
        .timestamp {
            font-size: 0.75rem;
            color: #999;
        }
        
        .node-detail {
            background: #f9f9f9;
            padding: 1rem;
            border-radius: 4px;
            margin-top: 1rem;
        }
        
        .node-detail h4 {
            margin-bottom: 0.5rem;
        }
        
        .node-detail pre {
            background: white;
            padding: 1rem;
            border-radius: 4px;
            overflow-x: auto;
            font-size: 0.875rem;
        }
    </style>
</head>
<body>
    <div class="header">
        <h1>🧠 ContextCarry</h1>
        <p>Knowledge Graph Browser</p>
    </div>
    
    <div class="container">
        <div class="stats" id="stats">
            <div class="stat-card">
                <h3 id="stat-nodes">-</h3>
                <p>Active Nodes</p>
            </div>
            <div class="stat-card">
                <h3 id="stat-sessions">-</h3>
                <p>Sessions</p>
            </div>
            <div class="stat-card">
                <h3 id="stat-edges">-</h3>
                <p>Edges</p>
            </div>
        </div>
        
        <div class="controls">
            <div class="controls-row">
                <div class="control-group">
                    <label>Project Path</label>
                    <input type="text" id="project-filter" placeholder="Filter by project...">
                </div>
                <div class="control-group">
                    <label>Type</label>
                    <select id="type-filter">
                        <option value="">All Types</option>
                        <option value="decision">Decision</option>
                        <option value="discovery">Discovery</option>
                        <option value="mistake">Mistake</option>
                        <option value="convention">Convention</option>
                        <option value="wip">WIP</option>
                    </select>
                </div>
                <div class="control-group">
                    <label>Status</label>
                    <select id="status-filter">
                        <option value="active">Active</option>
                        <option value="superseded">Superseded</option>
                        <option value="archived">Archived</option>
                        <option value="">All</option>
                    </select>
                </div>
                <button onclick="loadNodes()">Refresh</button>
            </div>
        </div>
        
        <div class="content">
            <div class="tabs">
                <button class="tab active" onclick="showTab('nodes')">Nodes</button>
                <button class="tab" onclick="showTab('sessions')">Sessions</button>
                <button class="tab" onclick="showTab('search')">Search</button>
            </div>
            
            <div id="nodes-tab" class="tab-content active">
                <div id="nodes-content">
                    <div class="loading">Loading nodes...</div>
                </div>
            </div>
            
            <div id="sessions-tab" class="tab-content">
                <div id="sessions-content">
                    <div class="loading">Loading sessions...</div>
                </div>
            </div>
            
            <div id="search-tab" class="tab-content">
                <div class="search-box">
                    <input type="text" id="search-input" placeholder="Search knowledge graph...">
                    <button onclick="performSearch()">Search</button>
                </div>
                <div id="search-content">
                    <div class="empty-state">Enter a search query to find relevant nodes</div>
                </div>
            </div>
        </div>
    </div>
    
    <script>
        // Load stats on page load
        async function loadStats() {
            try {
                const response = await fetch('/api/stats');
                const stats = await response.json();
                
                document.getElementById('stat-nodes').textContent = stats.nodes || 0;
                document.getElementById('stat-sessions').textContent = stats.sessions || 0;
                document.getElementById('stat-edges').textContent = stats.edges || 0;
            } catch (error) {
                console.error('Failed to load stats:', error);
            }
        }
        
        // Load nodes
        async function loadNodes() {
            const content = document.getElementById('nodes-content');
            content.innerHTML = '<div class="loading">Loading nodes...</div>';
            
            const params = new URLSearchParams();
            const projectPath = document.getElementById('project-filter').value;
            const nodeType = document.getElementById('type-filter').value;
            const status = document.getElementById('status-filter').value;
            
            if (projectPath) params.append('project_path', projectPath);
            if (nodeType) params.append('node_type', nodeType);
            if (status) params.append('status', status);
            params.append('limit', '100');
            
            try {
                const response = await fetch(`/api/nodes?${params}`);
                const data = await response.json();
                
                if (data.nodes && data.nodes.length > 0) {
                    renderNodes(data.nodes);
                } else {
                    content.innerHTML = '<div class="empty-state">No nodes found</div>';
                }
            } catch (error) {
                content.innerHTML = `<div class="error">Error loading nodes: ${error.message}</div>`;
            }
        }
        
        // Render nodes table
        function renderNodes(nodes) {
            const content = document.getElementById('nodes-content');
            
            let html = '<table><thead><tr>';
            html += '<th>Type</th>';
            html += '<th>Content</th>';
            html += '<th>Confidence</th>';
            html += '<th>Status</th>';
            html += '<th>Files</th>';
            html += '<th>Timestamp</th>';
            html += '</tr></thead><tbody>';
            
            nodes.forEach(node => {
                const typeClass = `type-${node.type}`;
                const content = node.content.length > 60 
                    ? node.content.substring(0, 60) + '...' 
                    : node.content;
                const files = node.related_files ? node.related_files.slice(0, 2).join(', ') : '-';
                const timestamp = node.timestamp 
                    ? new Date(node.timestamp).toLocaleDateString() 
                    : '-';
                
                html += `<tr>`;
                html += `<td><span class="type-badge ${typeClass}">${node.type}</span></td>`;
                html += `<td class="content-preview" title="${escapeHtml(node.content)}">${escapeHtml(content)}</td>`;
                html += `<td class="confidence-${node.confidence.toLowerCase()}">${node.confidence}</td>`;
                html += `<td class="status-${node.status}">${node.status}</td>`;
                html += `<td class="files-list">${escapeHtml(files)}</td>`;
                html += `<td class="timestamp">${timestamp}</td>`;
                html += `</tr>`;
            });
            
            html += '</tbody></table>';
            content.innerHTML = html;
        }
        
        // Load sessions
        async function loadSessions() {
            const content = document.getElementById('sessions-content');
            content.innerHTML = '<div class="loading">Loading sessions...</div>';
            
            const params = new URLSearchParams();
            const projectPath = document.getElementById('project-filter').value;
            if (projectPath) params.append('project_path', projectPath);
            params.append('limit', '50');
            
            try {
                const response = await fetch(`/api/sessions?${params}`);
                const data = await response.json();
                
                if (data.sessions && data.sessions.length > 0) {
                    renderSessions(data.sessions);
                } else {
                    content.innerHTML = '<div class="empty-state">No sessions found</div>';
                }
            } catch (error) {
                content.innerHTML = `<div class="error">Error loading sessions: ${error.message}</div>`;
            }
        }
        
        // Render sessions table
        function renderSessions(sessions) {
            const content = document.getElementById('sessions-content');
            
            let html = '<table><thead><tr>';
            html += '<th>Tool</th>';
            html += '<th>Turns</th>';
            html += '<th>Files Changed</th>';
            html += '<th>Timestamp</th>';
            html += '</tr></thead><tbody>';
            
            sessions.forEach(session => {
                const files = session.files_changed 
                    ? session.files_changed.slice(0, 3).join(', ') 
                    : '-';
                const timestamp = session.timestamp 
                    ? new Date(session.timestamp).toLocaleString() 
                    : '-';
                
                html += `<tr>`;
                html += `<td>${escapeHtml(session.tool_name)}</td>`;
                html += `<td>${session.turn_count}</td>`;
                html += `<td class="files-list">${escapeHtml(files)}</td>`;
                html += `<td class="timestamp">${timestamp}</td>`;
                html += `</tr>`;
            });
            
            html += '</tbody></table>';
            content.innerHTML = html;
        }
        
        // Perform search
        async function performSearch() {
            const query = document.getElementById('search-input').value.trim();
            if (!query) return;
            
            const content = document.getElementById('search-content');
            content.innerHTML = '<div class="loading">Searching...</div>';
            
            const params = new URLSearchParams();
            params.append('q', query);
            params.append('limit', '20');
            
            try {
                const response = await fetch(`/api/search?${params}`);
                const data = await response.json();
                
                if (data.results && data.results.length > 0) {
                    renderSearchResults(data.results);
                } else {
                    content.innerHTML = '<div class="empty-state">No results found</div>';
                }
            } catch (error) {
                content.innerHTML = `<div class="error">Error searching: ${error.message}</div>`;
            }
        }
        
        // Render search results
        function renderSearchResults(results) {
            const content = document.getElementById('search-content');
            
            let html = '<table><thead><tr>';
            html += '<th>Type</th>';
            html += '<th>Content</th>';
            html += '<th>Similarity</th>';
            html += '<th>Files</th>';
            html += '</tr></thead><tbody>';
            
            results.forEach(result => {
                const node = result.node;
                const typeClass = `type-${node.type}`;
                const content = node.content.length > 60 
                    ? node.content.substring(0, 60) + '...' 
                    : node.content;
                const files = node.related_files ? node.related_files.slice(0, 2).join(', ') : '-';
                
                html += `<tr>`;
                html += `<td><span class="type-badge ${typeClass}">${node.type}</span></td>`;
                html += `<td class="content-preview" title="${escapeHtml(node.content)}">${escapeHtml(content)}</td>`;
                html += `<td>${(result.similarity * 100).toFixed(1)}%</td>`;
                html += `<td class="files-list">${escapeHtml(files)}</td>`;
                html += `</tr>`;
            });
            
            html += '</tbody></table>';
            content.innerHTML = html;
        }
        
        // Switch tabs
        function showTab(tabName) {
            // Hide all tabs
            document.querySelectorAll('.tab-content').forEach(tab => {
                tab.classList.remove('active');
            });
            document.querySelectorAll('.tab').forEach(tab => {
                tab.classList.remove('active');
            });
            
            // Show selected tab
            document.getElementById(`${tabName}-tab`).classList.add('active');
            event.target.classList.add('active');
            
            // Load data if needed
            if (tabName === 'sessions') {
                loadSessions();
            }
        }
        
        // Escape HTML
        function escapeHtml(text) {
            if (!text) return '';
            const div = document.createElement('div');
            div.textContent = text;
            return div.innerHTML;
        }
        
        // Handle enter key in search
        document.getElementById('search-input')?.addEventListener('keypress', function(e) {
            if (e.key === 'Enter') {
                performSearch();
            }
        });
        
        // Initial load
        loadStats();
        loadNodes();
    </script>
</body>
</html>
"""


# Create the application instance
app = create_ui_app()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=7863)
