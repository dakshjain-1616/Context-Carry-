"""Knowledge extractor for extracting decisions, discoveries, mistakes, conventions, and WIPs."""

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional

from contextcarry.extractor.session_parser import Session, Turn


@dataclass
class KnowledgeNode:
    """An extracted knowledge node."""
    node_type: str  # decision, discovery, mistake, convention, wip
    content: str
    confidence: str  # HIGH, MEDIUM, LOW
    related_files: list[str] = field(default_factory=list)
    timestamp: Optional[datetime] = None
    source_turn: Optional[int] = None
    metadata: dict[str, Any] = field(default_factory=dict)
    
    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = datetime.utcnow()


class PatternDetector(ABC):
    """Base class for pattern detectors."""
    
    def __init__(self, node_type: str):
        """Initialize the detector.
        
        Args:
            node_type: The type of node this detector produces
        """
        self.node_type = node_type
    
    @abstractmethod
    def detect(self, text: str) -> list[KnowledgeNode]:
        """Detect patterns in text and return knowledge nodes.
        
        Args:
            text: The text to analyze
            
        Returns:
            List of detected knowledge nodes
        """
        pass
    
    def _extract_context(self, text: str, match_start: int, match_end: int, context_chars: int = 100) -> str:
        """Extract context around a match.
        
        Args:
            text: Full text
            match_start: Start position of match
            match_end: End position of match
            context_chars: Number of characters of context to include
            
        Returns:
            Context string including the match
        """
        start = max(0, match_start - context_chars)
        end = min(len(text), match_end + context_chars)
        
        context = text[start:end]
        
        # Clean up the context
        context = context.strip()
        # Remove excessive whitespace
        context = re.sub(r'\s+', ' ', context)
        
        return context
    
    def _calculate_confidence(self, text: str, patterns: list[str]) -> str:
        """Calculate confidence based on pattern matches.
        
        Args:
            text: The text to analyze
            patterns: List of regex patterns that indicate this type
            
        Returns:
            Confidence level: HIGH, MEDIUM, or LOW
        """
        match_count = 0
        for pattern in patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            match_count += len(list(matches))
        
        if match_count >= 2:
            return "HIGH"
        elif match_count == 1:
            return "MEDIUM"
        else:
            return "LOW"


class DecisionDetector(PatternDetector):
    """Detector for decision statements.
    
    Finds phrases like:
    - "let's use"
    - "we'll go with"
    - "decided to"
    - "better to"
    - "I recommend we"
    - "we should use"
    - "going with"
    - "let's implement"
    """
    
    PATTERNS = [
        r"let['']s\s+(?:use|go\s+with|implement|choose|adopt)",
        r"we['']ll\s+(?:go\s+with|use|implement|choose|adopt)",
        r"decided\s+(?:to|on)\s+",
        r"(?:it['']s\s+)?better\s+to\s+",
        r"I\s+(?:recommend|suggest)\s+(?:we|using|going\s+with)",
        r"we\s+should\s+(?:use|go\s+with|implement|choose|adopt)",
        r"going\s+with\s+",
        r"(?:will|should)\s+use\s+",
        r"(?:opt|settle)\s+(?:for|on)\s+",
        r"(?:the\s+)?(?:best|right)\s+(?:approach|solution|choice|option)\s+is\s+to",
    ]
    
    def __init__(self):
        super().__init__("decision")
    
    def detect(self, text: str) -> list[KnowledgeNode]:
        """Detect decision statements in text."""
        nodes = []
        
        for pattern in self.PATTERNS:
            for match in re.finditer(pattern, text, re.IGNORECASE):
                context = self._extract_context(text, match.start(), match.end())
                
                # Extract the decision statement (up to end of sentence or clause)
                decision_text = self._extract_decision(text, match.end())
                
                confidence = self._calculate_confidence(context, self.PATTERNS)
                
                node = KnowledgeNode(
                    node_type=self.node_type,
                    content=f"Decision: {decision_text}",
                    confidence=confidence,
                    metadata={
                        "trigger_phrase": match.group(0),
                        "context": context
                    }
                )
                nodes.append(node)
        
        return nodes
    
    def _extract_decision(self, text: str, start_pos: int) -> str:
        """Extract the full decision statement from position."""
        # Find end of sentence or reasonable boundary
        remainder = text[start_pos:]
        
        # Look for sentence end
        sentence_end = re.search(r'[.!?](?:\s|$)', remainder)
        if sentence_end:
            decision = remainder[:sentence_end.end()].strip()
        else:
            # Look for clause end (comma, semicolon, or newline)
            clause_end = re.search(r'[,;]|\n', remainder)
            if clause_end:
                decision = remainder[:clause_end.start()].strip()
            else:
                decision = remainder[:100].strip()  # Limit to 100 chars
        
        # Clean up
        decision = re.sub(r'\s+', ' ', decision)
        return decision


class DiscoveryDetector(PatternDetector):
    """Detector for discoveries and realizations.
    
    Finds phrases like:
    - "found that"
    - "turns out"
    - "discovered"
    - "realized"
    - "it seems that"
    - "I see that"
    - "now I understand"
    """
    
    PATTERNS = [
        r"found\s+(?:that|out)\s+",
        r"turns?\s+out\s+(?:that\s+)?",
        r"discovered\s+(?:that\s+)?",
        r"realized\s+(?:that\s+)?",
        r"it\s+(?:seems?|appears?)\s+(?:that\s+)?",
        r"I\s+(?:see|understand|notice)\s+(?:that\s+)?",
        r"now\s+I\s+(?:see|understand|know)",
        r"(?:the\s+)?(?:problem|issue|reason|cause)\s+is\s+that",
        r"what\s+happened\s+is",
        r"the\s+key\s+(?:insight|finding)\s+is",
    ]
    
    def __init__(self):
        super().__init__("discovery")
    
    def detect(self, text: str) -> list[KnowledgeNode]:
        """Detect discoveries in text."""
        nodes = []
        
        for pattern in self.PATTERNS:
            for match in re.finditer(pattern, text, re.IGNORECASE):
                context = self._extract_context(text, match.start(), match.end())
                discovery_text = self._extract_discovery(text, match.end())
                
                confidence = self._calculate_confidence(context, self.PATTERNS)
                
                node = KnowledgeNode(
                    node_type=self.node_type,
                    content=f"Discovery: {discovery_text}",
                    confidence=confidence,
                    metadata={
                        "trigger_phrase": match.group(0),
                        "context": context
                    }
                )
                nodes.append(node)
        
        return nodes
    
    def _extract_discovery(self, text: str, start_pos: int) -> str:
        """Extract the discovery statement."""
        remainder = text[start_pos:]
        
        # Find end of sentence
        sentence_end = re.search(r'[.!?](?:\s|$)', remainder)
        if sentence_end:
            discovery = remainder[:sentence_end.end()].strip()
        else:
            discovery = remainder[:150].strip()
        
        discovery = re.sub(r'\s+', ' ', discovery)
        return discovery


class MistakeDetector(PatternDetector):
    """Detector for mistakes and lessons learned.
    
    Finds phrases like:
    - "doesn't work because"
    - "caused an error"
    - "the issue was"
    - "mistake was"
    - "avoid"
    - "don't use X because"
    - "shouldn't"
    - "failed because"
    """
    
    PATTERNS = [
        r"(?:doesn['']t|didn['']t)\s+work\s+(?:because|due\s+to)",
        r"caused\s+(?:an?\s+)?(?:error|issue|problem|failure)",
        r"the\s+(?:issue|problem|error|mistake|bug)\s+(?:was|is)\s+",
        r"(?:avoid|don['']t|shouldn['']t|mustn['']t)\s+(?:use|do|try|attempt)",
        r"failed\s+(?:because|due\s+to)",
        r"(?:was|is)\s+(?:wrong|incorrect|broken|buggy)",
        r"(?:not|never)\s+(?:use|do|try)\s+",
        r"lesson\s+(?:learned|from\s+this)",
        r"(?:remember|note)\s+(?:to|that)\s+(?:not|never)",
        r"(?:this|that)\s+(?:won['']t|will\s+not)\s+work",
    ]
    
    def __init__(self):
        super().__init__("mistake")
    
    def detect(self, text: str) -> list[KnowledgeNode]:
        """Detect mistakes and lessons in text."""
        nodes = []
        
        for pattern in self.PATTERNS:
            for match in re.finditer(pattern, text, re.IGNORECASE):
                context = self._extract_context(text, match.start(), match.end())
                lesson_text = self._extract_lesson(text, match.start(), match.end())
                
                confidence = self._calculate_confidence(context, self.PATTERNS)
                
                node = KnowledgeNode(
                    node_type=self.node_type,
                    content=f"Lesson: {lesson_text}",
                    confidence=confidence,
                    metadata={
                        "trigger_phrase": match.group(0),
                        "context": context
                    }
                )
                nodes.append(node)
        
        return nodes
    
    def _extract_lesson(self, text: str, match_start: int, match_end: int) -> str:
        """Extract the lesson learned."""
        # Include some context before and after
        start = max(0, match_start - 50)
        end = min(len(text), match_end + 150)
        
        lesson = text[start:end].strip()
        lesson = re.sub(r'\s+', ' ', lesson)
        return lesson


class ConventionDetector(PatternDetector):
    """Detector for conventions and standards.
    
    Finds phrases like:
    - "always"
    - "from now on"
    - "convention is"
    - "standard is"
    - "we should always"
    - "best practice"
    - "rule of thumb"
    """
    
    PATTERNS = [
        r"\balways\b.*\b(?:use|do|follow|apply)\b",
        r"from\s+now\s+on",
        r"(?:the\s+)?convention\s+(?:is|should\s+be)\s+",
        r"(?:the\s+)?standard\s+(?:is|should\s+be)\s+",
        r"we\s+should\s+always",
        r"best\s+practice\s+(?:is|to)\s+",
        r"rule\s+of\s+thumb",
        r"(?:make\s+sure|ensure)\s+(?:to|you)\s+always",
        r"(?:going|moving)\s+forward",
        r"(?:let['']s|we\s+will)\s+(?:adopt|follow|establish)\s+(?:the\s+)?(?:convention|standard|practice)",
    ]
    
    def __init__(self):
        super().__init__("convention")
    
    def detect(self, text: str) -> list[KnowledgeNode]:
        """Detect conventions in text."""
        nodes = []
        
        for pattern in self.PATTERNS:
            for match in re.finditer(pattern, text, re.IGNORECASE):
                context = self._extract_context(text, match.start(), match.end())
                convention_text = self._extract_convention(text, match.start(), match.end())
                
                confidence = self._calculate_confidence(context, self.PATTERNS)
                
                node = KnowledgeNode(
                    node_type=self.node_type,
                    content=f"Convention: {convention_text}",
                    confidence=confidence,
                    metadata={
                        "trigger_phrase": match.group(0),
                        "context": context
                    }
                )
                nodes.append(node)
        
        return nodes
    
    def _extract_convention(self, text: str, match_start: int, match_end: int) -> str:
        """Extract the convention statement."""
        # Include context before and after
        start = max(0, match_start - 30)
        end = min(len(text), match_end + 150)
        
        convention = text[start:end].strip()
        convention = re.sub(r'\s+', ' ', convention)
        return convention


class WIPDetector(PatternDetector):
    """Detector for work-in-progress notes.
    
    Finds phrases like:
    - "I've started"
    - "partially done"
    - "still need to"
    - "next step is"
    - "TODO"
    - "in progress"
    - "working on"
    """
    
    PATTERNS = [
        r"I['']ve\s+(?:started|begun)",
        r"partially\s+(?:done|complete|implemented)",
        r"still\s+(?:need|have)\s+to",
        r"next\s+(?:step|thing|task)\s+(?:is|to)\s+",
        r"TODO[:\s]",
        r"FIXME[:\s]",
        r"(?:in\s+progress|being\s+worked\s+on)",
        r"working\s+on\s+",
        r"(?:haven['']t|have\s+not)\s+(?:finished|completed|done)",
        r"(?:will|need\s+to)\s+(?:continue|finish|complete)",
        r"(?:remaining|outstanding|pending)\s+(?:work|tasks|items)",
        r"(?:upcoming|planned)\s+(?:steps|tasks|work)",
    ]
    
    def __init__(self):
        super().__init__("wip")
    
    def detect(self, text: str) -> list[KnowledgeNode]:
        """Detect WIP notes in text."""
        nodes = []
        
        for pattern in self.PATTERNS:
            for match in re.finditer(pattern, text, re.IGNORECASE):
                context = self._extract_context(text, match.start(), match.end())
                wip_text = self._extract_wip(text, match.start(), match.end())
                
                confidence = self._calculate_confidence(context, self.PATTERNS)
                
                node = KnowledgeNode(
                    node_type=self.node_type,
                    content=f"WIP: {wip_text}",
                    confidence=confidence,
                    metadata={
                        "trigger_phrase": match.group(0),
                        "context": context
                    }
                )
                nodes.append(node)
        
        return nodes
    
    def _extract_wip(self, text: str, match_start: int, match_end: int) -> str:
        """Extract the WIP statement."""
        # Include context before and after
        start = max(0, match_start - 30)
        end = min(len(text), match_end + 150)
        
        wip = text[start:end].strip()
        wip = re.sub(r'\s+', ' ', wip)
        return wip


class KnowledgeExtractor:
    """Main extractor that runs all pattern detectors on sessions."""
    
    def __init__(self):
        """Initialize with all pattern detectors."""
        self.detectors = [
            DecisionDetector(),
            DiscoveryDetector(),
            MistakeDetector(),
            ConventionDetector(),
            WIPDetector(),
        ]
    
    def extract(self, session: Session) -> list[KnowledgeNode]:
        """Extract knowledge nodes from a session.
        
        Parses the session into turns and runs all pattern detectors
        on each assistant turn.
        
        Args:
            session: The parsed session to analyze
            
        Returns:
            List of extracted knowledge nodes
        """
        all_nodes = []
        
        # Process each assistant turn
        for i, turn in enumerate(session.turns):
            if turn.role != "assistant":
                continue
            
            # Run all detectors on this turn
            for detector in self.detectors:
                nodes = detector.detect(turn.content)
                
                # Add metadata to each node
                for node in nodes:
                    node.source_turn = i
                    node.timestamp = session.timestamp
                    
                    # Extract file mentions from the turn
                    node.related_files = self._extract_files(turn.content)
                
                all_nodes.extend(nodes)
        
        return all_nodes
    
    def _extract_files(self, text: str) -> list[str]:
        """Extract file path mentions from text.
        
        Args:
            text: Text to analyze
            
        Returns:
            List of file paths mentioned
        """
        from contextcarry.extractor.file_tracker import FileTracker
        tracker = FileTracker()
        return tracker.extract_files(text)
    
    def extract_from_text(
        self,
        text: str,
        related_files: Optional[list[str]] = None
    ) -> list[KnowledgeNode]:
        """Extract knowledge nodes from raw text.
        
        Args:
            text: The text to analyze
            related_files: Optional list of related file paths
            
        Returns:
            List of extracted knowledge nodes
        """
        all_nodes = []
        
        for detector in self.detectors:
            nodes = detector.detect(text)
            
            for node in nodes:
                if related_files:
                    node.related_files = related_files
            
            all_nodes.extend(nodes)
        
        return all_nodes
