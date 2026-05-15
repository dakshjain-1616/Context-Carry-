"""Main FastAPI proxy server for ContextCarry."""

import asyncio
from contextlib import asynccontextmanager
from typing import Any

from fastapi import BackgroundTasks, FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from contextcarry.graph.db import GraphDB
from contextcarry.proxy.openai_proxy import OpenAIProxy
from contextcarry.proxy.anthropic_proxy import AnthropicProxy
from contextcarry.proxy.ollama_proxy import OllamaProxy


# Global proxy instances
openai_proxy: OpenAIProxy | None = None
anthropic_proxy: AnthropicProxy | None = None
ollama_proxy: OllamaProxy | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage application lifespan."""
    # Startup
    global openai_proxy, anthropic_proxy, ollama_proxy
    
    db = GraphDB()
    openai_proxy = OpenAIProxy(db)
    anthropic_proxy = AnthropicProxy(db)
    ollama_proxy = OllamaProxy(db)
    
    yield
    
    # Shutdown
    if openai_proxy:
        await openai_proxy.close()
    if anthropic_proxy:
        await anthropic_proxy.close()
    if ollama_proxy:
        await ollama_proxy.close()


def create_app() -> FastAPI:
    """Create and configure the FastAPI application.
    
    Returns:
        Configured FastAPI app
    """
    app = FastAPI(
        title="ContextCarry Proxy",
        description="Proxy server for capturing AI tool sessions",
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
    
    # Health check endpoint
    @app.get("/health")
    async def health_check() -> dict:
        """Health check endpoint."""
        return {"status": "healthy", "service": "contextcarry-proxy"}
    
    # OpenAI proxy routes
    @app.api_route("/proxy/openai/{path:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH"])
    async def openai_proxy_route(
        request: Request,
        path: str,
        background_tasks: BackgroundTasks
    ) -> Response:
        """Proxy route for OpenAI API."""
        if openai_proxy is None:
            return Response(
                content='{"error": "Proxy not initialized"}',
                status_code=503,
                media_type="application/json"
            )
        return await openai_proxy.handle_request(request, path, background_tasks)
    
    # Anthropic proxy routes
    @app.api_route("/proxy/anthropic/{path:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH"])
    async def anthropic_proxy_route(
        request: Request,
        path: str,
        background_tasks: BackgroundTasks
    ) -> Response:
        """Proxy route for Anthropic API."""
        if anthropic_proxy is None:
            return Response(
                content='{"error": "Proxy not initialized"}',
                status_code=503,
                media_type="application/json"
            )
        return await anthropic_proxy.handle_request(request, path, background_tasks)
    
    # Ollama proxy routes
    @app.api_route("/proxy/ollama/{path:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH"])
    async def ollama_proxy_route(
        request: Request,
        path: str,
        background_tasks: BackgroundTasks
    ) -> Response:
        """Proxy route for Ollama API."""
        if ollama_proxy is None:
            return Response(
                content='{"error": "Proxy not initialized"}',
                status_code=503,
                media_type="application/json"
            )
        return await ollama_proxy.handle_request(request, path, background_tasks)
    
    # API info endpoint
    @app.get("/")
    async def root() -> dict:
        """Root endpoint with API info."""
        return {
            "name": "ContextCarry Proxy",
            "version": "0.1.0",
            "endpoints": {
                "openai": "/proxy/openai/*",
                "anthropic": "/proxy/anthropic/*",
                "ollama": "/proxy/ollama/*",
                "health": "/health"
            }
        }
    
    return app


# Create the application instance
app = create_app()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=7862)
