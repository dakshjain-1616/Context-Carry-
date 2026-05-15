"""SQLite graph database for storing knowledge nodes, edges, and sessions."""

import json
import sqlite3
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Optional

import numpy as np
from sentence_transformers import SentenceTransformer


@dataclass
class Node:
    """A knowledge node in the graph."""
    node_id: str
    node_type: str  # decision, discovery, mistake, convention, wip
    content: str
    project_path: str
    related_files: list[str] = field(default_factory=list)
    timestamp: datetime = field(default_factory=datetime.utcnow)
    source_session_id: Optional[str] = None
    source_tool: Optional[str] = None
    confidence: str = "MEDIUM"  # HIGH, MEDIUM, LOW
    status: str = "active"  # active, superseded, archived
    embedding: Optional[bytes] = None


@dataclass
class Edge:
    """An edge connecting two nodes in the graph."""
    edge_id: str
    source_node_id: str
    target_node_id: str
    edge_type: str
    created_at: datetime = field(default_factory=datetime.utcnow)


@dataclass
class SessionRecord:
    """A captured AI session."""
    session_id: str
    project_path: str
    tool_name: str
    turn_count: int
    timestamp: datetime
    files_changed: list[str] = field(default_factory=list)
    messages: Optional[list[dict]] = None
    response: Optional[dict] = None


class GraphDB:
    """SQLite-based graph database for knowledge storage."""

    def __init__(self, db_path: Optional[str] = None):
        """Initialize the graph database.
        
        Args:
            db_path: Path to SQLite database file. Defaults to ~/.contextcarry/graph.db
        """
        if db_path is None:
            db_path = Path.home() / ".contextcarry" / "graph.db"
        
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        
        self._embedding_model: Optional[SentenceTransformer] = None
        self._model_lock = False
        
        self._init_db()
    
    def _get_connection(self) -> sqlite3.Connection:
        """Get a database connection with row factory."""
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn
    
    def _init_db(self) -> None:
        """Initialize database schema."""
        with self._get_connection() as conn:
            # Nodes table
            conn.execute("""
                CREATE TABLE IF NOT EXISTS nodes (
                    node_id TEXT PRIMARY KEY,
                    type TEXT NOT NULL,
                    content TEXT NOT NULL,
                    project_path TEXT NOT NULL,
                    related_files TEXT,
                    timestamp TEXT NOT NULL,
                    source_session_id TEXT,
                    source_tool TEXT,
                    confidence TEXT DEFAULT 'MEDIUM',
                    status TEXT DEFAULT 'active',
                    embedding BLOB
                )
            """)
            
            # Edges table
            conn.execute("""
                CREATE TABLE IF NOT EXISTS edges (
                    edge_id TEXT PRIMARY KEY,
                    source_node_id TEXT NOT NULL,
                    target_node_id TEXT NOT NULL,
                    edge_type TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (source_node_id) REFERENCES nodes(node_id),
                    FOREIGN KEY (target_node_id) REFERENCES nodes(node_id)
                )
            """)
            
            # Sessions table
            conn.execute("""
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    project_path TEXT NOT NULL,
                    tool_name TEXT NOT NULL,
                    turn_count INTEGER DEFAULT 0,
                    timestamp TEXT NOT NULL,
                    files_changed TEXT,
                    messages TEXT,
                    response TEXT
                )
            """)
            
            # Create indexes for faster queries
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_nodes_project ON nodes(project_path)
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_nodes_type ON nodes(type)
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_nodes_status ON nodes(status)
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_nodes_timestamp ON nodes(timestamp)
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_edges_source ON edges(source_node_id)
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_edges_target ON edges(target_node_id)
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_sessions_project ON sessions(project_path)
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_sessions_timestamp ON sessions(timestamp)
            """)
            
            conn.commit()
    
    def _get_embedding_model(self) -> SentenceTransformer:
        """Lazy-load the sentence transformer model."""
        if self._embedding_model is None:
            if self._model_lock:
                raise RuntimeError("Model is already being loaded")
            self._model_lock = True
            try:
                # Use CPU-only mode
                self._embedding_model = SentenceTransformer(
                    'all-MiniLM-L6-v2',
                    device='cpu'
                )
            finally:
                self._model_lock = False
        return self._embedding_model
    
    def _embed_text(self, text: str) -> bytes:
        """Generate embedding for text and return as bytes."""
        model = self._get_embedding_model()
        embedding = model.encode(text, convert_to_numpy=True)
        return embedding.astype(np.float32).tobytes()
    
    def add_node(self, node: Node) -> str:
        """Add a node to the graph.
        
        Args:
            node: The node to add
            
        Returns:
            The node_id of the added node
        """
        if not node.node_id:
            node.node_id = str(uuid.uuid4())
        
        # Generate embedding if not provided
        if node.embedding is None:
            try:
                node.embedding = self._embed_text(node.content)
            except Exception as e:
                # Log error but don't fail - embedding is optional
                print(f"Warning: Failed to generate embedding: {e}")
                node.embedding = None
        
        with self._get_connection() as conn:
            conn.execute(
                """
                INSERT INTO nodes 
                (node_id, type, content, project_path, related_files, timestamp, 
                 source_session_id, source_tool, confidence, status, embedding)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    node.node_id,
                    node.node_type,
                    node.content,
                    node.project_path,
                    json.dumps(node.related_files) if node.related_files else "[]",
                    node.timestamp.isoformat(),
                    node.source_session_id,
                    node.source_tool,
                    node.confidence,
                    node.status,
                    node.embedding
                )
            )
            conn.commit()
        
        return node.node_id
    
    def add_edge(self, edge: Edge) -> str:
        """Add an edge between two nodes.
        
        Args:
            edge: The edge to add
            
        Returns:
            The edge_id of the added edge
        """
        if not edge.edge_id:
            edge.edge_id = str(uuid.uuid4())
        
        with self._get_connection() as conn:
            conn.execute(
                """
                INSERT INTO edges 
                (edge_id, source_node_id, target_node_id, edge_type, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    edge.edge_id,
                    edge.source_node_id,
                    edge.target_node_id,
                    edge.edge_type,
                    edge.created_at.isoformat()
                )
            )
            conn.commit()
        
        return edge.edge_id
    
    def add_session(self, session: SessionRecord) -> str:
        """Add a captured session.
        
        Args:
            session: The session to add
            
        Returns:
            The session_id of the added session
        """
        if not session.session_id:
            session.session_id = str(uuid.uuid4())
        
        with self._get_connection() as conn:
            conn.execute(
                """
                INSERT INTO sessions 
                (session_id, project_path, tool_name, turn_count, timestamp, 
                 files_changed, messages, response)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session.session_id,
                    session.project_path,
                    session.tool_name,
                    session.turn_count,
                    session.timestamp.isoformat(),
                    json.dumps(session.files_changed) if session.files_changed else "[]",
                    json.dumps(session.messages) if session.messages else None,
                    json.dumps(session.response) if session.response else None
                )
            )
            conn.commit()
        
        return session.session_id
    
    def get_node(self, node_id: str) -> Optional[Node]:
        """Get a node by ID."""
        with self._get_connection() as conn:
            row = conn.execute(
                "SELECT * FROM nodes WHERE node_id = ?",
                (node_id,)
            ).fetchone()
            
            if row is None:
                return None
            
            return self._row_to_node(row)
    
    def get_nodes(
        self,
        project_path: Optional[str] = None,
        node_type: Optional[str] = None,
        status: Optional[str] = "active",
        limit: Optional[int] = None
    ) -> list[Node]:
        """Get nodes with optional filtering.
        
        Args:
            project_path: Filter by project path
            node_type: Filter by node type
            status: Filter by status (default: active)
            limit: Maximum number of nodes to return
            
        Returns:
            List of matching nodes
        """
        query = "SELECT * FROM nodes WHERE 1=1"
        params = []
        
        if project_path:
            query += " AND project_path = ?"
            params.append(project_path)
        
        if node_type:
            query += " AND type = ?"
            params.append(node_type)
        
        if status:
            query += " AND status = ?"
            params.append(status)
        
        query += " ORDER BY timestamp DESC"
        
        if limit:
            query += f" LIMIT {limit}"
        
        with self._get_connection() as conn:
            rows = conn.execute(query, params).fetchall()
            return [self._row_to_node(row) for row in rows]
    
    def update_status(self, node_id: str, status: str) -> bool:
        """Update the status of a node.
        
        Args:
            node_id: The node to update
            status: New status (active, superseded, archived)
            
        Returns:
            True if update succeeded
        """
        with self._get_connection() as conn:
            cursor = conn.execute(
                "UPDATE nodes SET status = ? WHERE node_id = ?",
                (status, node_id)
            )
            conn.commit()
            return cursor.rowcount > 0
    
    def get_sessions(
        self,
        project_path: Optional[str] = None,
        limit: Optional[int] = None
    ) -> list[SessionRecord]:
        """Get sessions with optional filtering."""
        query = "SELECT * FROM sessions WHERE 1=1"
        params = []
        
        if project_path:
            query += " AND project_path = ?"
            params.append(project_path)
        
        query += " ORDER BY timestamp DESC"
        
        if limit:
            query += f" LIMIT {limit}"
        
        with self._get_connection() as conn:
            rows = conn.execute(query, params).fetchall()
            return [self._row_to_session(row) for row in rows]
    
    def get_session(self, session_id: str) -> Optional[SessionRecord]:
        """Get a session by ID."""
        with self._get_connection() as conn:
            row = conn.execute(
                "SELECT * FROM sessions WHERE session_id = ?",
                (session_id,)
            ).fetchone()
            
            if row is None:
                return None
            
            return self._row_to_session(row)
    
    def search_similar(
        self,
        query_text: str,
        project_path: Optional[str] = None,
        limit: int = 10
    ) -> list[tuple[Node, float]]:
        """Search for semantically similar nodes.
        
        Args:
            query_text: Text to search for
            project_path: Optional project path filter
            limit: Maximum results
            
        Returns:
            List of (node, similarity_score) tuples
        """
        try:
            query_embedding = self._embed_text(query_text)
            query_vector = np.frombuffer(query_embedding, dtype=np.float32)
        except Exception as e:
            print(f"Warning: Failed to generate query embedding: {e}")
            return []
        
        # Get all nodes with embeddings
        nodes = self.get_nodes(project_path=project_path, status="active")
        
        results = []
        for node in nodes:
            if node.embedding is None:
                continue
            
            node_vector = np.frombuffer(node.embedding, dtype=np.float32)
            
            # Cosine similarity
            similarity = np.dot(query_vector, node_vector) / (
                np.linalg.norm(query_vector) * np.linalg.norm(node_vector)
            )
            
            results.append((node, float(similarity)))
        
        # Sort by similarity descending
        results.sort(key=lambda x: x[1], reverse=True)
        
        return results[:limit]
    
    def archive_old_nodes(self, days: int) -> int:
        """Archive nodes older than specified days.
        
        Args:
            days: Number of days
            
        Returns:
            Number of nodes archived
        """
        cutoff = (datetime.utcnow() - timedelta(days=days)).isoformat()
        
        with self._get_connection() as conn:
            cursor = conn.execute(
                """
                UPDATE nodes 
                SET status = 'archived' 
                WHERE timestamp < ? AND status = 'active'
                """,
                (cutoff,)
            )
            conn.commit()
            return cursor.rowcount
    
    def get_stats(self) -> dict[str, Any]:
        """Get database statistics."""
        with self._get_connection() as conn:
            node_count = conn.execute(
                "SELECT COUNT(*) FROM nodes WHERE status = 'active'"
            ).fetchone()[0]
            
            session_count = conn.execute(
                "SELECT COUNT(*) FROM sessions"
            ).fetchone()[0]
            
            edge_count = conn.execute(
                "SELECT COUNT(*) FROM edges"
            ).fetchone()[0]
            
            type_counts = {}
            for row in conn.execute(
                "SELECT type, COUNT(*) FROM nodes WHERE status = 'active' GROUP BY type"
            ):
                type_counts[row[0]] = row[1]
            
            return {
                "nodes": node_count,
                "sessions": session_count,
                "edges": edge_count,
                "by_type": type_counts
            }
    
    def _row_to_node(self, row: sqlite3.Row) -> Node:
        """Convert a database row to a Node."""
        return Node(
            node_id=row["node_id"],
            node_type=row["type"],
            content=row["content"],
            project_path=row["project_path"],
            related_files=json.loads(row["related_files"] or "[]"),
            timestamp=datetime.fromisoformat(row["timestamp"]),
            source_session_id=row["source_session_id"],
            source_tool=row["source_tool"],
            confidence=row["confidence"] or "MEDIUM",
            status=row["status"] or "active",
            embedding=row["embedding"]
        )
    
    def _row_to_session(self, row: sqlite3.Row) -> SessionRecord:
        """Convert a database row to a SessionRecord."""
        messages = None
        if row["messages"]:
            try:
                messages = json.loads(row["messages"])
            except json.JSONDecodeError:
                pass
        
        response = None
        if row["response"]:
            try:
                response = json.loads(row["response"])
            except json.JSONDecodeError:
                pass
        
        return SessionRecord(
            session_id=row["session_id"],
            project_path=row["project_path"],
            tool_name=row["tool_name"],
            turn_count=row["turn_count"] or 0,
            timestamp=datetime.fromisoformat(row["timestamp"]),
            files_changed=json.loads(row["files_changed"] or "[]"),
            messages=messages,
            response=response
        )
