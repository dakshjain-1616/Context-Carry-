"""Context Brief generator for creating tool-specific briefs from knowledge nodes."""

import tiktoken
from dataclasses import dataclass
from typing import Optional

from contextcarry.graph.query import ScoredNode


@dataclass
class BriefConfig:
    """Configuration for brief generation."""
    max_tokens: int = 500
    model: str = "cl100k_base"
    include_scores: bool = False


class BriefGenerator:
    """Generator for creating context briefs from knowledge nodes."""
    
    # Type display names
    TYPE_NAMES = {
        "decision": "Decisions",
        "discovery": "Discoveries",
        "mistake": "Lessons Learned",
        "convention": "Conventions",
        "wip": "Work in Progress"
    }
    
    # Type emojis for visual distinction
    TYPE_EMOJIS = {
        "decision": "🎯",
        "discovery": "💡",
        "mistake": "⚠️",
        "convention": "📋",
        "wip": "🔨"
    }
    
    def __init__(self, config: Optional[BriefConfig] = None):
        """Initialize the brief generator.
        
        Args:
            config: Optional configuration for brief generation
        """
        self.config = config or BriefConfig()
        self.tokenizer = tiktoken.get_encoding(self.config.model)
    
    def generate(
        self,
        scored_nodes: list[ScoredNode],
        target_tool: str = "claude"
    ) -> str:
        """Generate a context brief from scored nodes.
        
        Groups nodes by type and generates a compact markdown brief.
        Keeps total under max_tokens by truncating lowest-scoring nodes first.
        
        Args:
            scored_nodes: List of scored knowledge nodes
            target_tool: Target tool for formatting (claude, cursor, gemini)
            
        Returns:
            Generated brief as markdown string
        """
        if not scored_nodes:
            return ""
        
        # Group nodes by type
        grouped = self._group_by_type(scored_nodes)
        
        # Generate content based on target tool
        if target_tool.lower() == "cursor":
            return self._generate_cursor_format(grouped)
        elif target_tool.lower() == "gemini":
            return self._generate_gemini_format(grouped)
        else:
            return self._generate_claude_format(grouped)
    
    def _group_by_type(self, scored_nodes: list[ScoredNode]) -> dict[str, list[ScoredNode]]:
        """Group scored nodes by their type.
        
        Args:
            scored_nodes: List of scored nodes
            
        Returns:
            Dict mapping type to list of nodes
        """
        grouped: dict[str, list[ScoredNode]] = {
            "decision": [],
            "discovery": [],
            "mistake": [],
            "convention": [],
            "wip": []
        }
        
        for node in scored_nodes:
            node_type = node.node.node_type
            if node_type in grouped:
                grouped[node_type].append(node)
        
        # Sort each group by final score descending
        for node_type in grouped:
            grouped[node_type].sort(key=lambda x: x.final_score, reverse=True)
        
        return grouped
    
    def _generate_claude_format(self, grouped: dict[str, list[ScoredNode]]) -> str:
        """Generate brief in Claude Code format.
        
        Uses ## headers and bullet points.
        
        Args:
            grouped: Grouped nodes by type
            
        Returns:
            Formatted brief string
        """
        sections = []
        
        # Header
        sections.append("[ContextCarry] Previous Context")
        sections.append("")
        
        # Process each type in priority order
        type_order = ["decision", "mistake", "discovery", "convention", "wip"]
        
        for node_type in type_order:
            nodes = grouped.get(node_type, [])
            if not nodes:
                continue
            
            type_name = self.TYPE_NAMES.get(node_type, node_type.title())
            emoji = self.TYPE_EMOJIS.get(node_type, "")
            
            sections.append(f"## {emoji} {type_name}")
            
            for scored in nodes:
                content = self._clean_content(scored.node.content)
                if self.config.include_scores:
                    content = f"[{scored.final_score:.2f}] {content}"
                sections.append(f"- {content}")
            
            sections.append("")
        
        brief = "\n".join(sections)
        brief = self._truncate_to_tokens(brief)
        
        return brief
    
    def _generate_cursor_format(self, grouped: dict[str, list[ScoredNode]]) -> str:
        """Generate brief in Cursor format.
        
        Uses plain prose, no headers (Cursor rules format).
        
        Args:
            grouped: Grouped nodes by type
            
        Returns:
            Formatted brief string
        """
        sections = []
        
        # Header
        sections.append("[ContextCarry] Context from previous sessions:")
        sections.append("")
        
        # Process each type
        type_order = ["decision", "mistake", "discovery", "convention", "wip"]
        
        for node_type in type_order:
            nodes = grouped.get(node_type, [])
            if not nodes:
                continue
            
            type_name = self.TYPE_NAMES.get(node_type, node_type.title())
            
            # Cursor format: type name as sentence starter
            items = []
            for scored in nodes:
                content = self._clean_content(scored.node.content)
                items.append(content)
            
            if items:
                sections.append(f"{type_name}: {'. '.join(items)}.")
        
        brief = " ".join(sections)
        brief = self._truncate_to_tokens(brief)
        
        return brief
    
    def _generate_gemini_format(self, grouped: dict[str, list[ScoredNode]]) -> str:
        """Generate brief in Gemini CLI format.
        
        Uses concise, single paragraph per section.
        
        Args:
            grouped: Grouped nodes by type
            
        Returns:
            Formatted brief string
        """
        sections = []
        
        # Header
        sections.append("[ContextCarry] Previous context:")
        
        # Process each type
        type_order = ["decision", "mistake", "discovery", "convention", "wip"]
        
        for node_type in type_order:
            nodes = grouped.get(node_type, [])
            if not nodes:
                continue
            
            type_name = self.TYPE_NAMES.get(node_type, node_type.title())
            
            # Gemini format: concise paragraph
            items = []
            for scored in nodes[:3]:  # Limit to top 3 per type for Gemini
                content = self._clean_content(scored.node.content)
                items.append(content)
            
            if items:
                sections.append(f"{type_name}: {'; '.join(items)}.")
        
        brief = " ".join(sections)
        brief = self._truncate_to_tokens(brief)
        
        return brief
    
    def _clean_content(self, content: str) -> str:
        """Clean up content for display.
        
        Args:
            content: Raw content string
            
        Returns:
            Cleaned content string
        """
        # Remove type prefix if present
        prefixes = ["Decision: ", "Discovery: ", "Lesson: ", "Convention: ", "WIP: "]
        for prefix in prefixes:
            if content.startswith(prefix):
                content = content[len(prefix):]
        
        # Truncate if too long
        if len(content) > 200:
            content = content[:197] + "..."
        
        # Clean up whitespace
        content = " ".join(content.split())
        
        return content
    
    def _truncate_to_tokens(self, text: str) -> str:
        """Truncate text to fit within max_tokens.
        
        Truncates by removing lowest-priority content first.
        
        Args:
            text: The text to truncate
            
        Returns:
            Truncated text
        """
        tokens = self.tokenizer.encode(text)
        
        if len(tokens) <= self.config.max_tokens:
            return text
        
        # Truncate tokens and decode
        truncated_tokens = tokens[:self.config.max_tokens]
        
        # Try to decode
        try:
            truncated_text = self.tokenizer.decode(truncated_tokens)
        except Exception:
            # Fallback: rough character-based truncation
            avg_chars_per_token = len(text) / len(tokens)
            max_chars = int(self.config.max_tokens * avg_chars_per_token)
            truncated_text = text[:max_chars]
        
        # Add truncation indicator
        if not truncated_text.endswith("..."):
            truncated_text = truncated_text.rstrip() + "..."
        
        return truncated_text
    
    def estimate_tokens(self, text: str) -> int:
        """Estimate token count for text.
        
        Args:
            text: The text to estimate
            
        Returns:
            Estimated token count
        """
        tokens = self.tokenizer.encode(text)
        return len(tokens)
    
    def generate_for_files(
        self,
        scored_nodes: list[ScoredNode],
        current_files: list[str],
        target_tool: str = "claude"
    ) -> str:
        """Generate a brief focused on specific files.
        
        Args:
            scored_nodes: List of scored knowledge nodes
            current_files: List of currently relevant files
            target_tool: Target tool for formatting
            
        Returns:
            Generated brief string
        """
        # Filter to nodes related to current files
        file_nodes = []
        for scored in scored_nodes:
            node_files = set(f.lower() for f in scored.node.related_files)
            current_files_set = set(f.lower() for f in current_files)
            
            if node_files & current_files_set:
                # Boost score for file relevance
                scored.file_relevance_score = 1.0
                file_nodes.append(scored)
        
        if not file_nodes:
            # Fall back to all nodes if no file matches
            return self.generate(scored_nodes, target_tool)
        
        # Re-sort by boosted scores
        file_nodes.sort(key=lambda x: x.final_score, reverse=True)
        
        return self.generate(file_nodes, target_tool)
