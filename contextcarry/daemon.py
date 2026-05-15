"""Daemon manager for running ContextCarry in the background."""

import os
import signal
import subprocess
import sys
from pathlib import Path
from typing import Optional

import psutil


class DaemonManager:
    """Manages the ContextCarry daemon process."""
    
    DEFAULT_PID_FILE = Path.home() / ".contextcarry" / "daemon.pid"
    DEFAULT_LOG_FILE = Path.home() / ".contextcarry" / "daemon.log"
    DEFAULT_PORT = 7862
    
    def __init__(
        self,
        pid_file: Optional[str] = None,
        log_file: Optional[str] = None,
        port: int = DEFAULT_PORT
    ):
        """Initialize the daemon manager.
        
        Args:
            pid_file: Path to PID file
            log_file: Path to log file
            port: Port to run proxy server on
        """
        self.pid_file = Path(pid_file) if pid_file else self.DEFAULT_PID_FILE
        self.log_file = Path(log_file) if log_file else self.DEFAULT_LOG_FILE
        self.port = port
        
        # Ensure directories exist
        self.pid_file.parent.mkdir(parents=True, exist_ok=True)
        self.log_file.parent.mkdir(parents=True, exist_ok=True)
    
    def start(self) -> dict:
        """Start the daemon in the background.
        
        Returns:
            Dict with status information
        """
        # Check if already running
        if self.is_running():
            pid = self._read_pid()
            return {
                "success": False,
                "message": f"Daemon already running (PID: {pid})",
                "pid": pid,
                "status": "already_running"
            }
        
        # Get the module path
        module_path = Path(__file__).parent / "proxy" / "server.py"
        
        # Start the daemon process
        try:
            # Open log file
            log_fd = open(self.log_file, 'a')
            
            # Start process
            process = subprocess.Popen(
                [sys.executable, "-m", "uvicorn", "contextcarry.proxy.server:app", 
                 "--host", "0.0.0.0", 
                 "--port", str(self.port),
                 "--log-level", "info"],
                stdout=log_fd,
                stderr=log_fd,
                start_new_session=True,
                cwd=str(Path(__file__).parent.parent)
            )
            
            # Write PID file
            self._write_pid(process.pid)
            
            # Also start UI server
            self._start_ui_server()
            
            return {
                "success": True,
                "message": f"Daemon started (PID: {process.pid})",
                "pid": process.pid,
                "status": "started",
                "proxy_url": f"http://localhost:{self.port}",
                "export_commands": self._get_export_commands()
            }
            
        except Exception as e:
            return {
                "success": False,
                "message": f"Failed to start daemon: {e}",
                "status": "error"
            }
    
    def _start_ui_server(self) -> None:
        """Start the UI server in the background."""
        try:
            ui_port = self.port + 1  # UI runs on next port
            
            log_fd = open(self.log_file, 'a')
            
            subprocess.Popen(
                [sys.executable, "-m", "uvicorn", "contextcarry.ui.server:app",
                 "--host", "0.0.0.0",
                 "--port", str(ui_port),
                 "--log-level", "info"],
                stdout=log_fd,
                stderr=log_fd,
                start_new_session=True,
                cwd=str(Path(__file__).parent.parent)
            )
        except Exception as e:
            print(f"Warning: Failed to start UI server: {e}")
    
    def stop(self) -> dict:
        """Stop the daemon.
        
        Returns:
            Dict with status information
        """
        pid = self._read_pid()
        
        if pid is None:
            return {
                "success": False,
                "message": "Daemon not running (no PID file)",
                "status": "not_running"
            }
        
        try:
            # Try to terminate the process
            process = psutil.Process(pid)
            process.terminate()
            
            # Wait for process to terminate
            try:
                process.wait(timeout=5)
            except psutil.TimeoutExpired:
                # Force kill if not terminated
                process.kill()
            
            # Remove PID file
            self._remove_pid()
            
            # Also stop UI server
            self._stop_ui_server()
            
            return {
                "success": True,
                "message": f"Daemon stopped (PID: {pid})",
                "pid": pid,
                "status": "stopped"
            }
            
        except psutil.NoSuchProcess:
            # Process doesn't exist
            self._remove_pid()
            return {
                "success": True,
                "message": f"Daemon process not found (PID: {pid}), removed stale PID file",
                "status": "stopped"
            }
        except Exception as e:
            return {
                "success": False,
                "message": f"Error stopping daemon: {e}",
                "status": "error"
            }
    
    def _stop_ui_server(self) -> None:
        """Stop the UI server."""
        try:
            ui_port = self.port + 1
            # Find process using the UI port
            for proc in psutil.process_iter(['pid', 'name', 'cmdline']):
                try:
                    cmdline = proc.info.get('cmdline', [])
                    if cmdline and str(ui_port) in ' '.join(cmdline):
                        proc.terminate()
                        try:
                            proc.wait(timeout=3)
                        except psutil.TimeoutExpired:
                            proc.kill()
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
        except Exception:
            pass
    
    def status(self) -> dict:
        """Get daemon status.
        
        Returns:
            Dict with status information
        """
        pid = self._read_pid()
        
        if pid is None:
            return {
                "running": False,
                "message": "Daemon not running",
                "pid": None,
                "proxy_url": None,
                "ui_url": None
            }
        
        try:
            process = psutil.Process(pid)
            if process.is_running():
                return {
                    "running": True,
                    "message": f"Daemon running (PID: {pid})",
                    "pid": pid,
                    "proxy_url": f"http://localhost:{self.port}",
                    "ui_url": f"http://localhost:{self.port + 1}",
                    "export_commands": self._get_export_commands()
                }
            else:
                # Stale PID file
                self._remove_pid()
                return {
                    "running": False,
                    "message": "Daemon not running (stale PID file removed)",
                    "pid": None,
                    "proxy_url": None,
                    "ui_url": None
                }
        except psutil.NoSuchProcess:
            self._remove_pid()
            return {
                "running": False,
                "message": "Daemon not running (stale PID file removed)",
                "pid": None,
                "proxy_url": None,
                "ui_url": None
            }
    
    def is_running(self) -> bool:
        """Check if daemon is running.
        
        Returns:
            True if daemon is running
        """
        pid = self._read_pid()
        if pid is None:
            return False
        
        try:
            process = psutil.Process(pid)
            return process.is_running()
        except psutil.NoSuchProcess:
            self._remove_pid()
            return False
    
    def _read_pid(self) -> Optional[int]:
        """Read PID from file.
        
        Returns:
            PID or None if not found
        """
        try:
            if self.pid_file.exists():
                pid = int(self.pid_file.read_text().strip())
                return pid
        except (ValueError, IOError):
            pass
        return None
    
    def _write_pid(self, pid: int) -> None:
        """Write PID to file.
        
        Args:
            pid: Process ID to write
        """
        try:
            self.pid_file.write_text(str(pid))
        except IOError as e:
            print(f"Warning: Could not write PID file: {e}")
    
    def _remove_pid(self) -> None:
        """Remove PID file."""
        try:
            if self.pid_file.exists():
                self.pid_file.unlink()
        except IOError:
            pass
    
    def _get_export_commands(self) -> dict:
        """Get shell export commands for proxy configuration.
        
        Returns:
            Dict with export commands for different tools
        """
        proxy_url = f"http://localhost:{self.port}"
        
        return {
            "openai": f"export OPENAI_BASE_URL={proxy_url}/proxy/openai/v1",
            "anthropic": f"export ANTHROPIC_BASE_URL={proxy_url}/proxy/anthropic",
            "ollama": f"export OLLAMA_HOST={proxy_url}/proxy/ollama",
            "all": f"""
# ContextCarry Proxy Configuration
export OPENAI_BASE_URL={proxy_url}/proxy/openai/v1
export ANTHROPIC_BASE_URL={proxy_url}/proxy/anthropic
export OLLAMA_HOST={proxy_url}/proxy/ollama
"""
        }
    
    def restart(self) -> dict:
        """Restart the daemon.
        
        Returns:
            Dict with status information
        """
        stop_result = self.stop()
        start_result = self.start()
        
        return {
            "success": start_result.get("success", False),
            "stop_result": stop_result,
            "start_result": start_result
        }
    
    def get_logs(self, lines: int = 50) -> str:
        """Get recent daemon logs.
        
        Args:
            lines: Number of lines to return
            
        Returns:
            Log content
        """
        try:
            if not self.log_file.exists():
                return "No log file found"
            
            # Read last N lines
            with open(self.log_file, 'r') as f:
                all_lines = f.readlines()
                return ''.join(all_lines[-lines:])
        except Exception as e:
            return f"Error reading logs: {e}"
