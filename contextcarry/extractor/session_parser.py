"""Session parser for parsing raw sessions into structured turns."""

import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional


@dataclass
class Turn:
    """A single turn in a conversation."""
    role: str  # "user" or "assistant"
    content: str
    timestamp: Optional[datetime] = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Session:
    """A parsed AI session."""
    session_id: str
    project_path: str
    tool_name: str
    turns: list[Turn] = field(default_factory=list)
    timestamp: datetime = field(default_factory=datetime.utcnow)
    metadata: dict[str, Any] = field(default_factory=dict)
    
    @property
    def turn_count(self) -> int:
        """Get the number of turns in the session."""
        return len(self.turns)
    
    def get_user_turns(self) -> list[Turn]:
        """Get all user turns."""
        return [t for t in self.turns if t.role == "user"]
    
    def get_assistant_turns(self) -> list[Turn]:
        """Get all assistant turns."""
        return [t for t in self.turns if t.role == "assistant"]
    
    def get_last_user_turn(self) -> Optional[Turn]:
        """Get the most recent user turn."""
        user_turns = self.get_user_turns()
        return user_turns[-1] if user_turns else None
    
    def get_last_assistant_turn(self) -> Optional[Turn]:
        """Get the most recent assistant turn."""
        assistant_turns = self.get_assistant_turns()
        return assistant_turns[-1] if assistant_turns else None


class SessionParser:
    """Parser for extracting structured turns from raw session data."""
    
    def __init__(self):
        """Initialize the session parser."""
        pass
    
    def parse(
        self,
        session_id: str,
        project_path: str,
        tool_name: str,
        messages: list[dict],
        response: Optional[dict] = None,
        timestamp: Optional[datetime] = None
    ) -> Session:
        """Parse a raw session into a structured Session object.
        
        Args:
            session_id: Unique session identifier
            project_path: Path to the project
            tool_name: Name of the AI tool (e.g., "claude", "cursor")
            messages: List of message dictionaries from the API request
            response: Optional response dictionary from the API
            timestamp: Optional session timestamp
            
        Returns:
            Parsed Session object
        """
        session = Session(
            session_id=session_id,
            project_path=project_path,
            tool_name=tool_name,
            timestamp=timestamp or datetime.utcnow()
        )
        
        # Parse request messages
        for msg in messages:
            turn = self._parse_message(msg)
            if turn:
                session.turns.append(turn)
        
        # Parse response if present
        if response:
            response_turn = self._parse_response(response, tool_name)
            if response_turn:
                session.turns.append(response_turn)
        
        return session
    
    def _parse_message(self, msg: dict) -> Optional[Turn]:
        """Parse a single message into a Turn.
        
        Args:
            msg: Message dictionary from API
            
        Returns:
            Parsed Turn or None if invalid
        """
        if not isinstance(msg, dict):
            return None
        
        role = msg.get("role", "")
        content = self._extract_content(msg)
        
        if not content:
            return None
        
        # Normalize role
        if role in ["user", "human"]:
            role = "user"
        elif role in ["assistant", "ai", "model"]:
            role = "assistant"
        else:
            # Skip system messages and other non-conversational roles
            if role not in ["user", "assistant"]:
                return None
        
        return Turn(
            role=role,
            content=content,
            metadata={
                "name": msg.get("name"),
                "function_call": msg.get("function_call"),
                "tool_calls": msg.get("tool_calls"),
            }
        )
    
    def _extract_content(self, msg: dict) -> str:
        """Extract text content from a message.
        
        Handles various message formats:
        - Simple string content
        - List of content parts (OpenAI vision API)
        - Tool calls and function calls
        """
        content = msg.get("content")
        
        if content is None:
            return ""
        
        if isinstance(content, str):
            return content
        
        if isinstance(content, list):
            # Handle multi-part content (e.g., vision API)
            texts = []
            for part in content:
                if isinstance(part, dict):
                    if part.get("type") == "text":
                        texts.append(part.get("text", ""))
                    elif part.get("type") == "image_url":
                        texts.append("[image]")
                elif isinstance(part, str):
                    texts.append(part)
            return " ".join(texts)
        
        return str(content)
    
    def _parse_response(self, response: dict, tool_name: str) -> Optional[Turn]:
        """Parse an API response into a Turn.
        
        Args:
            response: Response dictionary from API
            tool_name: Name of the AI tool
            
        Returns:
            Parsed Turn or None if invalid
        """
        content = ""
        
        # OpenAI format
        if "choices" in response:
            choices = response.get("choices", [])
            if choices:
                choice = choices[0]
                message = choice.get("message", {})
                content = self._extract_content(message)
        
        # Anthropic format
        elif "content" in response:
            response_content = response.get("content")
            if isinstance(response_content, list):
                texts = []
                for block in response_content:
                    if isinstance(block, dict):
                        if block.get("type") == "text":
                            texts.append(block.get("text", ""))
                        elif block.get("type") == "tool_use":
                            texts.append(f"[tool: {block.get('name', 'unknown')}]")
                content = " ".join(texts)
            elif isinstance(response_content, str):
                content = response_content
        
        # Ollama format
        elif "message" in response:
            message = response.get("message", {})
            content = self._extract_content(message)
        
        # Simple content field
        elif "text" in response:
            content = response.get("text", "")
        
        # Response content field
        elif "response" in response:
            content = response.get("response", "")
        
        if not content:
            return None
        
        return Turn(
            role="assistant",
            content=content,
            metadata={
                "model": response.get("model"),
                "usage": response.get("usage"),
                "finish_reason": response.get("choices", [{}])[0].get("finish_reason")
                if "choices" in response else None
            }
        )
    
    def parse_openai_format(
        self,
        session_id: str,
        project_path: str,
        request_body: dict,
        response_body: dict,
        timestamp: Optional[datetime] = None
    ) -> Session:
        """Parse an OpenAI API session.
        
        Args:
            session_id: Unique session identifier
            project_path: Path to the project
            request_body: OpenAI API request body
            response_body: OpenAI API response body
            timestamp: Optional session timestamp
            
        Returns:
            Parsed Session object
        """
        messages = request_body.get("messages", [])
        
        return self.parse(
            session_id=session_id,
            project_path=project_path,
            tool_name="openai",
            messages=messages,
            response=response_body,
            timestamp=timestamp
        )
    
    def parse_anthropic_format(
        self,
        session_id: str,
        project_path: str,
        request_body: dict,
        response_body: dict,
        timestamp: Optional[datetime] = None
    ) -> Session:
        """Parse an Anthropic API session.
        
        Args:
            session_id: Unique session identifier
            project_path: Path to the project
            request_body: Anthropic API request body
            response_body: Anthropic API response body
            timestamp: Optional session timestamp
            
        Returns:
            Parsed Session object
        """
        # Convert Anthropic format to standard messages
        messages = []
        
        # Add system message if present
        system = request_body.get("system")
        if system:
            messages.append({
                "role": "system",
                "content": system if isinstance(system, str) else str(system)
            })
        
        # Add conversation messages
        for msg in request_body.get("messages", []):
            messages.append(msg)
        
        return self.parse(
            session_id=session_id,
            project_path=project_path,
            tool_name="anthropic",
            messages=messages,
            response=response_body,
            timestamp=timestamp
        )
    
    def parse_ollama_format(
        self,
        session_id: str,
        project_path: str,
        request_body: dict,
        response_body: dict,
        timestamp: Optional[datetime] = None
    ) -> Session:
        """Parse an Ollama API session.
        
        Args:
            session_id: Unique session identifier
            project_path: Path to the project
            request_body: Ollama API request body
            response_body: Ollama API response body
            timestamp: Optional session timestamp
            
        Returns:
            Parsed Session object
        """
        messages = request_body.get("messages", [])
        
        # If no messages, try to construct from prompt
        if not messages and "prompt" in request_body:
            messages = [{
                "role": "user",
                "content": request_body.get("prompt", "")
            }]
        
        return self.parse(
            session_id=session_id,
            project_path=project_path,
            tool_name="ollama",
            messages=messages,
            response=response_body,
            timestamp=timestamp
        )
    
    def extract_code_blocks(self, turn: Turn) -> list[dict]:
        """Extract code blocks from a turn.
        
        Args:
            turn: The turn to extract code from
            
        Returns:
            List of code blocks with language and content
        """
        code_blocks = []
        
        # Match markdown code blocks
        pattern = r'```(\w+)?\n(.*?)```'
        matches = re.finditer(pattern, turn.content, re.DOTALL)
        
        for match in matches:
            language = match.group(1) or "text"
            code = match.group(2).strip()
            code_blocks.append({
                "language": language,
                "code": code
            })
        
        return code_blocks
    
    def extract_file_mentions(self, turn: Turn) -> list[str]:
        """Extract file path mentions from a turn.
        
        Args:
            turn: The turn to extract files from
            
        Returns:
            List of file paths mentioned
        """
        # Pattern for file paths
        patterns = [
            # Markdown file references
            r'`([^`]+\.(?:py|js|ts|jsx|tsx|java|cpp|c|h|hpp|go|rs|rb|php|swift|kt|scala|rs|yaml|yml|json|toml|md|txt|sh|bash|zsh))`',
            # File path mentions
            r'(?:file|path|in|at)\s+[`\']?([\w\-/\\.]+\.(?:py|js|ts|jsx|tsx|java|cpp|c|h|hpp|go|rs|rb|php|swift|kt|scala|rs|yaml|yml|json|toml|md|txt|sh|bash|zsh))[`\']?',
            # General file paths
            r'([\w\-]+/[\w\-/\\.]+\.(?:py|js|ts|jsx|tsx|java|cpp|c|h|hpp|go|rs|rb|php|swift|kt|scala|rs|yaml|yml|json|toml|md|txt|sh|bash|zsh))',
        ]
        
        files = set()
        for pattern in patterns:
            matches = re.finditer(pattern, turn.content, re.IGNORECASE)
            for match in matches:
                path = match.group(1)
                if path and len(path) > 2:
                    files.add(path)
        
        return list(files)
