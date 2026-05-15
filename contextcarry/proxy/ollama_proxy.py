"""Ollama API proxy for intercepting requests and responses."""

import json
import uuid
from datetime import datetime
from typing import Any, Optional

import httpx
from fastapi import Request, Response

from contextcarry.graph.db import GraphDB, SessionRecord
from contextcarry.extractor.session_parser import SessionParser
from contextcarry.extractor.knowledge_extractor import KnowledgeExtractor
from contextcarry.graph.builder import GraphBuilder


class OllamaProxy:
    """Proxy for Ollama API requests."""
    
    DEFAULT_HOST = "localhost"
    DEFAULT_PORT = 11434
    
    def __init__(self, db: GraphDB, host: str = DEFAULT_HOST, port: int = DEFAULT_PORT):
        """Initialize with a database connection.
        
        Args:
            db: The graph database for storing sessions
            host: Ollama host (default: localhost)
            port: Ollama port (default: 11434)
        """
        self.db = db
        self.host = host
        self.port = port
        self.base_url = f"http://{host}:{port}"
        
        self.session_parser = SessionParser()
        self.knowledge_extractor = KnowledgeExtractor()
        self.graph_builder = GraphBuilder(db)
        self.client = httpx.AsyncClient(base_url=self.base_url, timeout=300.0)
    
    async def handle_request(
        self,
        request: Request,
        path: str,
        background_tasks: Optional[Any] = None
    ) -> Response:
        """Handle an incoming Ollama API request.
        
        Args:
            request: The incoming FastAPI request
            path: The API path (e.g., /api/chat)
            background_tasks: FastAPI background tasks
            
        Returns:
            The proxied response
        """
        # Read request body
        body = await request.body()
        
        # Parse request JSON
        try:
            request_data = json.loads(body) if body else {}
        except json.JSONDecodeError:
            request_data = {}
        
        # Get headers to forward
        headers = self._prepare_headers(request)
        
        # Forward request to Ollama
        try:
            response = await self.client.request(
                method=request.method,
                url=f"/{path}",
                headers=headers,
                content=body,
                params=dict(request.query_params)
            )
            
            # Read response content
            response_content = response.content
            
            # Try to parse response as JSON
            try:
                response_data = json.loads(response_content)
            except json.JSONDecodeError:
                response_data = {"raw": response_content.decode('utf-8', errors='replace')}
            
            # Capture session if this is a chat or generate request
            if "chat" in path or "generate" in path:
                if background_tasks:
                    background_tasks.add_task(
                        self._capture_session,
                        request_data,
                        response_data,
                        request.headers.get("user-agent", "unknown")
                    )
                else:
                    await self._capture_session(
                        request_data,
                        response_data,
                        request.headers.get("user-agent", "unknown")
                    )
            
            # Return proxied response
            return Response(
                content=response_content,
                status_code=response.status_code,
                headers=dict(response.headers)
            )
            
        except httpx.RequestError as e:
            return Response(
                content=json.dumps({
                    "error": f"Proxy error: {str(e)}. Is Ollama running on {self.host}:{self.port}?"
                }),
                status_code=502,
                media_type="application/json"
            )
        except httpx.ConnectError as e:
            return Response(
                content=json.dumps({
                    "error": f"Cannot connect to Ollama at {self.base_url}. Is Ollama running?"
                }),
                status_code=503,
                media_type="application/json"
            )
    
    def _prepare_headers(self, request: Request) -> dict[str, str]:
        """Prepare headers for forwarding to Ollama.
        
        Args:
            request: The incoming request
            
        Returns:
            Headers dict for the forwarded request
        """
        headers = {}
        
        # Forward content-type
        if "content-type" in request.headers:
            headers["content-type"] = request.headers["content-type"]
        
        return headers
    
    async def _capture_session(
        self,
        request_data: dict,
        response_data: dict,
        user_agent: str
    ) -> None:
        """Capture a session to the database.
        
        Args:
            request_data: The request data
            response_data: The response data
            user_agent: The user agent string
        """
        try:
            # Generate session ID
            session_id = str(uuid.uuid4())
            
            # Detect project path
            project_path = self._detect_project_path()
            
            # Detect tool name
            tool_name = self._detect_tool(user_agent, request_data)
            
            # Count turns
            messages = request_data.get("messages", [])
            if not messages and "prompt" in request_data:
                # Single-turn generation
                messages = [{"role": "user", "content": request_data["prompt"]}]
            turn_count = len(messages)
            
            # Extract files changed
            files_changed = self._extract_files_from_messages(messages)
            
            # Store raw session
            session_record = SessionRecord(
                session_id=session_id,
                project_path=project_path,
                tool_name=tool_name,
                turn_count=turn_count,
                timestamp=datetime.utcnow(),
                files_changed=files_changed,
                messages=messages,
                response=response_data
            )
            self.db.add_session(session_record)
            
            # Parse session and extract knowledge
            session = self.session_parser.parse_ollama_format(
                session_id=session_id,
                project_path=project_path,
                request_body=request_data,
                response_body=response_data,
                timestamp=session_record.timestamp
            )
            
            # Extract knowledge nodes
            knowledge_nodes = self.knowledge_extractor.extract(session)
            
            # Add to graph
            if knowledge_nodes:
                self.graph_builder.add_knowledge_nodes(
                    nodes=knowledge_nodes,
                    project_path=project_path,
                    session_id=session_id,
                    tool_name=tool_name
                )
                
        except Exception as e:
            print(f"Error capturing session: {e}")
    
    def _detect_project_path(self) -> str:
        """Detect the current project path."""
        import os
        import subprocess
        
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
    
    def _detect_tool(self, user_agent: str, request_data: dict) -> str:
        """Detect which AI tool is being used."""
        ua_lower = user_agent.lower()
        
        if "ollama" in ua_lower:
            return "ollama"
        
        # Check model name
        model = request_data.get("model", "")
        if model:
            return f"ollama-{model}"
        
        return "ollama"
    
    def _extract_files_from_messages(self, messages: list[dict]) -> list[str]:
        """Extract file mentions from messages."""
        from contextcarry.extractor.file_tracker import FileTracker
        
        tracker = FileTracker()
        files = set()
        
        for msg in messages:
            content = msg.get("content", "")
            if isinstance(content, str):
                msg_files = tracker.extract_files(content)
                files.update(msg_files)
        
        return list(files)
    
    async def close(self) -> None:
        """Close the HTTP client."""
        await self.client.aclose()
