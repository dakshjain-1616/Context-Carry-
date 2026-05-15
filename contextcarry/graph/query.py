"""Graph query engine for finding relevant knowledge nodes."""

import math
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Optional

import numpy as np

from contextcarry.graph.db import GraphDB, Node


@dataclass
class ScoredNode:
    """A node with its relevance scores."""
    node: Node
    recency_score: float
    file_relevance_score: float
    type_weight: float
    semantic_score: float
    final_score: float


class GraphQuery:
    """Query engine for finding relevant knowledge nodes."""
    
    # Type weights for scoring
    TYPE_WEIGHTS = {
        "decision": 1.0,
        "discovery": 0.9,
        "mistake": 0.9,
        "convention": 0.8,
        "wip": 0.7
    }
    
    def __init__(self, db: GraphDB):
        """Initialize with a GraphDB instance.
        
        Args:
            db: The graph database to query
        """
        self.db = db
    
    def relevant_for(
        self,
        project_path: str,
        current_files: Optional[list[str]] = None,
        query_text: Optional[str] = None,
        max_results: int = 10
    ) -> list[ScoredNode]:
        """Find nodes relevant to the current context.
        
        Algorithm:
        1. Filter nodes by project_path and status==active
        2. Score each node:
           - Recency score: exponential decay (1.0 today, 0.5 at 7 days, 0.1 at 30+ days)
           - File relevance: 1.0 if current_files overlap with node.related_files, 0.3 otherwise
           - Type weight: decision=1.0, discovery=0.9, mistake=0.9, convention=0.8, wip=0.7
           - Semantic score: cosine similarity of node embedding to query_text embedding
        3. Final score = recency*0.3 + file_relevance*0.3 + type_weight*0.2 + semantic*0.2
        4. Return top max_results nodes sorted by score
        
        Args:
            project_path: The project path to filter by
            current_files: List of currently relevant file paths
            query_text: Optional text to match semantically
            max_results: Maximum number of results to return
            
        Returns:
            List of ScoredNode objects sorted by final_score descending
        """
        # Get all active nodes for this project
        nodes = self.db.get_nodes(project_path=project_path, status="active")
        
        if not nodes:
            return []
        
        # Pre-compute query embedding if query_text provided
        query_embedding = None
        if query_text:
            try:
                query_embedding = self._get_query_embedding(query_text)
            except Exception as e:
                print(f"Warning: Failed to get query embedding: {e}")
        
        scored_nodes = []
        for node in nodes:
            scores = self._score_node(node, current_files, query_embedding)
            scored_nodes.append(scores)
        
        # Sort by final score descending
        scored_nodes.sort(key=lambda x: x.final_score, reverse=True)
        
        return scored_nodes[:max_results]
    
    def _score_node(
        self,
        node: Node,
        current_files: Optional[list[str]],
        query_embedding: Optional[np.ndarray]
    ) -> ScoredNode:
        """Calculate all scores for a node."""
        recency_score = self._calculate_recency_score(node.timestamp)
        file_relevance_score = self._calculate_file_relevance(node, current_files)
        type_weight = self.TYPE_WEIGHTS.get(node.node_type, 0.5)
        semantic_score = self._calculate_semantic_score(node, query_embedding)
        
        # Final weighted score
        final_score = (
            recency_score * 0.3 +
            file_relevance_score * 0.3 +
            type_weight * 0.2 +
            semantic_score * 0.2
        )
        
        return ScoredNode(
            node=node,
            recency_score=recency_score,
            file_relevance_score=file_relevance_score,
            type_weight=type_weight,
            semantic_score=semantic_score,
            final_score=final_score
        )
    
    def _calculate_recency_score(self, timestamp: datetime) -> float:
        """Calculate recency score with exponential decay.
        
        - 1.0 for today
        - 0.5 for 7 days ago
        - 0.1 for 30+ days ago
        
        Formula: score = exp(-lambda * days)
        where lambda is chosen so that:
        - at 7 days: score = 0.5 = exp(-lambda * 7) => lambda = ln(2)/7 ≈ 0.099
        """
        now = datetime.utcnow()
        age = now - timestamp
        days = age.total_seconds() / (24 * 3600)
        
        if days < 0:
            days = 0
        
        # Exponential decay: half-life of 7 days
        lambda_val = math.log(2) / 7
        score = math.exp(-lambda_val * days)
        
        # Cap at 0.1 for very old items
        return max(score, 0.1)
    
    def _calculate_file_relevance(
        self,
        node: Node,
        current_files: Optional[list[str]]
    ) -> float:
        """Calculate file relevance score.
        
        Returns:
            1.0 if any current_files overlap with node.related_files
            0.3 otherwise (or if no files specified)
        """
        if not current_files or not node.related_files:
            return 0.3
        
        # Normalize paths for comparison
        current_set = set(self._normalize_path(f) for f in current_files)
        node_set = set(self._normalize_path(f) for f in node.related_files)
        
        # Check for overlap
        if current_set & node_set:
            return 1.0
        
        return 0.3
    
    def _normalize_path(self, path: str) -> str:
        """Normalize a file path for comparison."""
        # Remove leading ./ and normalize separators
        path = path.lstrip("./")
        return path.replace("\\", "/").lower()
    
    def _get_query_embedding(self, query_text: str) -> np.ndarray:
        """Get embedding for query text."""
        # Use the same model as the database
        from sentence_transformers import SentenceTransformer
        
        model = SentenceTransformer('all-MiniLM-L6-v2', device='cpu')
        embedding = model.encode(query_text, convert_to_numpy=True)
        return embedding.astype(np.float32)
    
    def _calculate_semantic_score(
        self,
        node: Node,
        query_embedding: Optional[np.ndarray]
    ) -> float:
        """Calculate semantic similarity score.
        
        Returns:
            Cosine similarity between node and query embeddings,
            or 0.5 if no query embedding provided
        """
        if query_embedding is None or node.embedding is None:
            return 0.5
        
        try:
            node_vector = np.frombuffer(node.embedding, dtype=np.float32)
            
            # Cosine similarity
            similarity = np.dot(query_embedding, node_vector) / (
                np.linalg.norm(query_embedding) * np.linalg.norm(node_vector) + 1e-8
            )
            
            # Normalize to 0-1 range (cosine similarity is -1 to 1)
            # Map -1,1 to 0,1: (similarity + 1) / 2
            normalized = (float(similarity) + 1) / 2
            
            return normalized
        except Exception as e:
            print(f"Warning: Failed to calculate semantic score: {e}")
            return 0.5
    
    def search_by_type(
        self,
        project_path: str,
        node_type: str,
        limit: int = 50
    ) -> list[Node]:
        """Search for nodes of a specific type.
        
        Args:
            project_path: The project path to filter by
            node_type: Type of nodes to find
            limit: Maximum number of results
            
        Returns:
            List of matching nodes
        """
        return self.db.get_nodes(
            project_path=project_path,
            node_type=node_type,
            status="active",
            limit=limit
        )
    
    def get_recent(
        self,
        project_path: str,
        days: int = 7,
        limit: int = 50
    ) -> list[Node]:
        """Get recently created nodes.
        
        Args:
            project_path: The project path to filter by
            days: Number of days to look back
            limit: Maximum number of results
            
        Returns:
            List of recent nodes
        """
        cutoff = datetime.utcnow() - timedelta(days=days)
        
        nodes = self.db.get_nodes(project_path=project_path, status="active")
        
        # Filter by date
        recent_nodes = [n for n in nodes if n.timestamp >= cutoff]
        
        # Sort by timestamp descending
        recent_nodes.sort(key=lambda x: x.timestamp, reverse=True)
        
        return recent_nodes[:limit]
    
    def get_related_nodes(
        self,
        node_id: str,
        edge_type: Optional[str] = None
    ) -> list[Node]:
        """Get nodes related to a given node.
        
        Args:
            node_id: The node to find relations for
            edge_type: Optional edge type filter
            
        Returns:
            List of related nodes
        """
        # This would require edge traversal - for now, return nodes
        # that share related_files with the given node
        node = self.db.get_node(node_id)
        if not node:
            return []
        
        # Find nodes with overlapping files
        all_nodes = self.db.get_nodes(
            project_path=node.project_path,
            status="active"
        )
        
        related = []
        node_files = set(self._normalize_path(f) for f in node.related_files)
        
        for other in all_nodes:
            if other.node_id == node_id:
                continue
            
            other_files = set(self._normalize_path(f) for f in other.related_files)
            if node_files & other_files:
                related.append(other)
        
        return related
