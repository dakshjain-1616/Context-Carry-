"""Brief injector for injecting context briefs at session start."""

import json
from typing import Any, Optional

from contextcarry.graph.db import GraphDB
from contextcarry.graph.query import GraphQuery
from contextcarry.briefer.generator import BriefGenerator, BriefConfig


class BriefInjector:
    """Injects context briefs into AI sessions at start."""
    
    def __init__(
        self,
        db: GraphDB,
        config: Optional[BriefConfig] = None,
        max_session_messages: int = 3
    ):
        """Initialize the brief injector.
        
        Args:
            db: The graph database
            config: Optional brief generation config
            max_session_messages: Max messages before considering it not a new session
        """
        self.db = db
        self.query = GraphQuery(db)
        self.generator = BriefGenerator(config)
        self.max_session_messages = max_session_messages
    
    def should_inject(self, messages: list[dict]) -> bool:
        """Check if we should inject a brief into this session.
        
        Args:
            messages: Current session messages
            
        Returns:
            True if we should inject a brief
        """
        # Skip if session already has too many messages
        if len(messages) > self.max_session_messages:
            return False
        
        # Skip if brief already injected
        for msg in messages:
            content = msg.get("content", "")
            if isinstance(content, str) and "[ContextCarry]" in content:
                return False
        
        return True
    
    def inject_into_messages(
        self,
        messages: list[dict],
        project_path: str,
        current_files: Optional[list[str]] = None,
        query_text: Optional[str] = None,
        target_tool: str = "claude"
    ) -> list[dict]:
        """Inject a context brief into the messages.
        
        Args:
            messages: Original messages list
            project_path: Current project path
            current_files: Optional list of currently relevant files
            query_text: Optional query text for semantic search
            target_tool: Target tool for formatting
            
        Returns:
            Modified messages list with brief injected
        """
        if not self.should_inject(messages):
            return messages
        
        # Generate brief
        brief = self.generate_brief(
            project_path=project_path,
            current_files=current_files,
            query_text=query_text,
            target_tool=target_tool
        )
        
        if not brief:
            return messages
        
        # Create new messages list
        new_messages = list(messages)
        
        # Check if there's a system message
        has_system = any(
            msg.get("role") == "system" for msg in new_messages
        )
        
        if has_system:
            # Prepend to existing system message
            new_messages = self._prepend_to_system(new_messages, brief)
        else:
            # Add as first user message
            new_messages = self._add_as_user_message(new_messages, brief)
        
        return new_messages
    
    def generate_brief(
        self,
        project_path: str,
        current_files: Optional[list[str]] = None,
        query_text: Optional[str] = None,
        target_tool: str = "claude"
    ) -> str:
        """Generate a context brief for the current context.
        
        Args:
            project_path: Current project path
            current_files: Optional list of currently relevant files
            query_text: Optional query text for semantic search
            target_tool: Target tool for formatting
            
        Returns:
            Generated brief string (empty if no relevant context)
        """
        # Query for relevant nodes
        scored_nodes = self.query.relevant_for(
            project_path=project_path,
            current_files=current_files,
            query_text=query_text,
            max_results=15
        )
        
        if not scored_nodes:
            return ""
        
        # Generate brief
        brief = self.generator.generate(scored_nodes, target_tool)
        
        return brief
    
    def _prepend_to_system(
        self,
        messages: list[dict],
        brief: str
    ) -> list[dict]:
        """Prepend brief to existing system message.
        
        Args:
            messages: Original messages
            brief: Brief to inject
            
        Returns:
            Modified messages
        """
        new_messages = []
        brief_injected = False
        
        for msg in messages:
            if msg.get("role") == "system" and not brief_injected:
                # Prepend brief to system message
                original_content = msg.get("content", "")
                if isinstance(original_content, str):
                    new_content = f"{brief}\n\n{original_content}"
                else:
                    # Handle non-string content
                    new_content = brief
                
                new_msg = dict(msg)
                new_msg["content"] = new_content
                new_messages.append(new_msg)
                brief_injected = True
            else:
                new_messages.append(msg)
        
        return new_messages
    
    def _add_as_user_message(
        self,
        messages: list[dict],
        brief: str
    ) -> list[dict]:
        """Add brief as a user message at the start.
        
        Args:
            messages: Original messages
            brief: Brief to inject
            
        Returns:
            Modified messages
        """
        brief_msg = {
            "role": "user",
            "content": brief
        }
        
        return [brief_msg] + messages
    
    def inject_into_request_body(
        self,
        request_body: dict,
        project_path: str,
        current_files: Optional[list[str]] = None,
        target_tool: str = "claude"
    ) -> dict:
        """Inject brief into an API request body.
        
        Args:
            request_body: Original request body
            project_path: Current project path
            current_files: Optional list of currently relevant files
            target_tool: Target tool for formatting
            
        Returns:
            Modified request body
        """
        # Handle different API formats
        if "messages" in request_body:
            # OpenAI/Anthropic format
            messages = request_body.get("messages", [])
            
            # Extract query text from last user message
            query_text = None
            for msg in reversed(messages):
                if msg.get("role") == "user":
                    content = msg.get("content", "")
                    if isinstance(content, str):
                        query_text = content
                    break
            
            new_messages = self.inject_into_messages(
                messages=messages,
                project_path=project_path,
                current_files=current_files,
                query_text=query_text,
                target_tool=target_tool
            )
            
            new_body = dict(request_body)
            new_body["messages"] = new_messages
            return new_body
        
        elif "prompt" in request_body:
            # Completion format (Ollama, etc.)
            brief = self.generate_brief(
                project_path=project_path,
                current_files=current_files,
                query_text=request_body.get("prompt"),
                target_tool=target_tool
            )
            
            if brief:
                new_body = dict(request_body)
                original_prompt = request_body.get("prompt", "")
                new_body["prompt"] = f"{brief}\n\n{original_prompt}"
                return new_body
        
        return request_body
    
    def get_injection_preview(
        self,
        project_path: str,
        current_files: Optional[list[str]] = None,
        target_tool: str = "claude"
    ) -> dict[str, Any]:
        """Get a preview of what would be injected.
        
        Args:
            project_path: Current project path
            current_files: Optional list of currently relevant files
            target_tool: Target tool for formatting
            
        Returns:
            Dict with preview information
        """
        # Query for relevant nodes
        scored_nodes = self.query.relevant_for(
            project_path=project_path,
            current_files=current_files,
            max_results=15
        )
        
        if not scored_nodes:
            return {
                "would_inject": False,
                "reason": "No relevant context found",
                "brief": "",
                "nodes_found": 0
            }
        
        # Generate brief
        brief = self.generator.generate(scored_nodes, target_tool)
        
        # Count by type
        type_counts = {}
        for scored in scored_nodes:
            node_type = scored.node.node_type
            type_counts[node_type] = type_counts.get(node_type, 0) + 1
        
        return {
            "would_inject": True,
            "reason": "Found relevant context",
            "brief": brief,
            "nodes_found": len(scored_nodes),
            "type_counts": type_counts,
            "estimated_tokens": self.generator.estimate_tokens(brief)
        }
