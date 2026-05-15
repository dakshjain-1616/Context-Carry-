"""File tracker for extracting file paths from text."""

import re
from pathlib import Path
from typing import Optional


class FileTracker:
    """Tracks file mentions in text using regex patterns."""
    
    # Common code file extensions
    CODE_EXTENSIONS = {
        'py', 'js', 'ts', 'jsx', 'tsx', 'java', 'cpp', 'c', 'h', 'hpp',
        'go', 'rs', 'rb', 'php', 'swift', 'kt', 'scala', 'rs', 'r',
        'm', 'mm', 'cs', 'fs', 'fsx', 'fsi', 'vb', 'pl', 'pm', 't',
        'lua', 'jl', 'ex', 'exs', 'elm', 'hs', 'lhs', 'ml', 'mli', 'erl',
        'hrl', 'clj', 'cljs', 'cljc', 'edn', 'scm', 'ss', 'rkt', 'scr',
        'yaml', 'yml', 'json', 'toml', 'ini', 'cfg', 'conf', 'config',
        'md', 'txt', 'rst', 'adoc', 'org', 'tex', 'bib',
        'sh', 'bash', 'zsh', 'fish', 'ps1', 'psm1', 'bat', 'cmd',
        'sql', 'ddl', 'prisma', 'graphql', 'gql',
        'html', 'htm', 'css', 'scss', 'sass', 'less', 'xml', 'svg',
        'dockerfile', 'dockerignore', 'gitignore', 'editorconfig',
    }
    
    # Config and data file extensions
    CONFIG_EXTENSIONS = {
        'yaml', 'yml', 'json', 'toml', 'ini', 'cfg', 'conf', 'config',
        'env', 'properties', 'xml', 'lock', 'sum',
    }
    
    def __init__(self):
        """Initialize the file tracker."""
        self.all_extensions = self.CODE_EXTENSIONS | self.CONFIG_EXTENSIONS
        self.extensions_pattern = '|'.join(sorted(self.all_extensions))
    
    def extract_files(self, text: str) -> list[str]:
        """Extract file paths from text.
        
        Uses multiple regex patterns to find file mentions:
        - Markdown code block file paths
        - Inline code file references
        - Explicit file mentions
        - Path-like strings
        
        Args:
            text: The text to analyze
            
        Returns:
            List of unique file paths found
        """
        files = set()
        
        # Pattern 1: Markdown code block with file path
        # ```python
        # # In file.py
        # code
        # ```
        pattern1 = re.finditer(
            r'```\w*\s*(?:#\s*(?:In|File|From)\s+)?[`\']?([\w\-./\\]+\.(?:' + self.extensions_pattern + r'))[`\']?',
            text,
            re.IGNORECASE | re.MULTILINE
        )
        for match in pattern1:
            files.add(self._normalize_path(match.group(1)))
        
        # Pattern 2: Inline code file references
        # `path/to/file.py` or 'path/to/file.py'
        pattern2 = re.finditer(
            r'[`\']([\w\-./\\]+\.(?:' + self.extensions_pattern + r'))[`\']',
            text
        )
        for match in pattern2:
            files.add(self._normalize_path(match.group(1)))
        
        # Pattern 3: Explicit file mentions
        # file: path/to/file.py
        # in path/to/file.py
        # at path/to/file.py
        pattern3 = re.finditer(
            r'(?:file|in|at|path|from|to)\s*[:\s]\s*[`\']?([\w\-./\\]+\.(?:' + self.extensions_pattern + r'))[`\']?',
            text,
            re.IGNORECASE
        )
        for match in pattern3:
            files.add(self._normalize_path(match.group(1)))
        
        # Pattern 4: Import/include statements
        # from module.path import
        # import module.path
        # include "path/to/file"
        pattern4 = re.finditer(
            r'(?:from|import)\s+([\w.]+)',
            text
        )
        for match in pattern4:
            module_path = match.group(1).replace('.', '/')
            # Try common extensions
            for ext in ['py', 'js', 'ts', 'java', 'go', 'rs']:
                files.add(f"{module_path}.{ext}")
        
        # Pattern 5: General path-like strings (more permissive)
        # Matches paths like src/components/Button.tsx or ./utils/helpers.py
        pattern5 = re.finditer(
            r'(?:\./|\.\\|[\w\-]+[/\\])+[\w\-]+\.(?:' + self.extensions_pattern + r')',
            text
        )
        for match in pattern5:
            files.add(self._normalize_path(match.group(0)))
        
        # Pattern 6: File operations
        # open('file.py'), read_file('file.py'), etc.
        pattern6 = re.finditer(
            r'(?:open|read|write|load|save|import|require)\s*\(\s*[\'"]([\w\-./\\]+\.(?:' + self.extensions_pattern + r'))[\'"]\s*\)',
            text,
            re.IGNORECASE
        )
        for match in pattern6:
            files.add(self._normalize_path(match.group(1)))
        
        # Pattern 7: Git-style file references
        # diff --git a/file.py b/file.py
        # --- a/file.py
        # +++ b/file.py
        pattern7 = re.finditer(
            r'(?:diff\s+--git|---|\+\+\+)\s+[ab]/([\w\-./\\]+\.(?:' + self.extensions_pattern + r'))',
            text
        )
        for match in pattern7:
            files.add(self._normalize_path(match.group(1)))
        
        # Filter out common false positives
        filtered_files = set()
        for f in files:
            if self._is_valid_file(f):
                filtered_files.add(f)
        
        return sorted(list(filtered_files))
    
    def _normalize_path(self, path: str) -> str:
        """Normalize a file path.
        
        Args:
            path: The path to normalize
            
        Returns:
            Normalized path
        """
        # Remove leading ./
        path = path.lstrip('./\\')
        # Normalize separators
        path = path.replace('\\', '/')
        # Lowercase for comparison
        return path.lower()
    
    def _is_valid_file(self, path: str) -> bool:
        """Check if a path looks like a valid file reference.
        
        Args:
            path: The path to check
            
        Returns:
            True if valid
        """
        # Skip URLs
        if path.startswith('http://') or path.startswith('https://'):
            return False
        
        # Skip very short paths (likely false positives)
        if len(path) < 3:
            return False
        
        # Skip paths with invalid characters
        if any(c in path for c in ['<', '>', '|', '*', '?']):
            return False
        
        # Check extension
        ext = path.split('.')[-1].lower() if '.' in path else ''
        if ext not in self.all_extensions:
            return False
        
        # Skip common false positive patterns
        false_patterns = [
            r'^\d+\.\d+\.\d+',  # Version numbers
            r'^v\d+',  # Version tags
            r'example\.',
            r'sample\.',
            r'test\d*\.',
            r'\.tmp$',
            r'\.temp$',
            r'\.bak$',
        ]
        
        for pattern in false_patterns:
            if re.search(pattern, path, re.IGNORECASE):
                return False
        
        return True
    
    def extract_with_context(self, text: str) -> list[dict]:
        """Extract files with surrounding context.
        
        Args:
            text: The text to analyze
            
        Returns:
            List of dicts with file path and context
        """
        results = []
        files = self.extract_files(text)
        
        for file_path in files:
            # Find context around this file mention
            context = self._get_context(text, file_path)
            results.append({
                "file": file_path,
                "context": context
            })
        
        return results
    
    def _get_context(self, text: str, file_path: str, context_chars: int = 100) -> str:
        """Get context around a file mention.
        
        Args:
            text: Full text
            file_path: The file to find context for
            context_chars: Characters of context to include
            
        Returns:
            Context string
        """
        # Escape special regex chars in path
        escaped_path = re.escape(file_path)
        
        # Find the file mention
        match = re.search(escaped_path, text, re.IGNORECASE)
        if not match:
            return ""
        
        start = max(0, match.start() - context_chars)
        end = min(len(text), match.end() + context_chars)
        
        context = text[start:end].strip()
        context = re.sub(r'\s+', ' ', context)
        
        return context
    
    def get_files_changed_in_session(
        self,
        text: str,
        project_path: Optional[str] = None
    ) -> list[str]:
        """Get files that appear to have been changed in a session.
        
        Looks for patterns indicating file modifications:
        - "created file.py"
        - "modified file.py"
        - "updated file.py"
        - "deleted file.py"
        
        Args:
            text: The text to analyze
            project_path: Optional project path for relative resolution
            
        Returns:
            List of changed file paths
        """
        changed_files = set()
        
        # Pattern: action + file
        action_patterns = [
            r'(?:created?|added)\s+(?:file\s+)?[`\']?([\w\-./\\]+\.(?:' + self.extensions_pattern + r'))[`\']?',
            r'(?:modified?|updated?|changed?)\s+(?:file\s+)?[`\']?([\w\-./\\]+\.(?:' + self.extensions_pattern + r'))[`\']?',
            r'(?:deleted?|removed?)\s+(?:file\s+)?[`\']?([\w\-./\\]+\.(?:' + self.extensions_pattern + r'))[`\']?',
            r'(?:wrote?|saved?)\s+(?:to\s+)?[`\']?([\w\-./\\]+\.(?:' + self.extensions_pattern + r'))[`\']?',
        ]
        
        for pattern in action_patterns:
            for match in re.finditer(pattern, text, re.IGNORECASE):
                file_path = self._normalize_path(match.group(1))
                if self._is_valid_file(file_path):
                    changed_files.add(file_path)
        
        return sorted(list(changed_files))
