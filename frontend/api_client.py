"""HTTP client connecting the ForgeAI Streamlit frontend to the FastAPI backend."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import httpx


class BackendAPIError(RuntimeError):
    """Sanitized API failure with machine-readable status and application error code."""

    def __init__(self, status_code: int, detail: Any):
        self.status_code = status_code
        if isinstance(detail, dict):
            self.error_code = str(detail.get("code", ""))
            self.message = str(detail.get("message", "The backend request failed."))
        else:
            self.error_code = ""
            self.message = str(detail)
        super().__init__(f"API {status_code}: {self.message}")


class BackendClient:
    """Thin synchronous client for ForgeAI FastAPI endpoints."""

    def __init__(self, base_url: str = "http://127.0.0.1:8000", timeout: float = 180.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        url = f"{self.base_url}{path}"
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.request(method, url, **kwargs)
            if resp.status_code >= 400:
                try:
                    detail = resp.json().get("detail", resp.text)
                except Exception:
                    detail = resp.text
                raise BackendAPIError(resp.status_code, detail)
            if "text/plain" in resp.headers.get("content-type", ""):
                return resp.text
            return resp.json()

    def health(self) -> Dict[str, Any]:
        return self._request("GET", "/api/health")

    def stats(self) -> Dict[str, Any]:
        return self._request("GET", "/api/stats")

    def list_projects(self) -> List[Dict[str, Any]]:
        return self._request("GET", "/api/projects")

    def create_project(self, name: str, brief: str) -> Dict[str, Any]:
        return self._request("POST", "/api/projects", json={"name": name, "brief": brief})

    def get_project(self, project_id: str) -> Dict[str, Any]:
        return self._request("GET", f"/api/projects/{project_id}")

    def get_versions(self, project_id: str) -> List[Dict[str, Any]]:
        return self._request("GET", f"/api/projects/{project_id}/versions")

    def delete_project(self, project_id: str) -> Dict[str, Any]:
        return self._request("DELETE", f"/api/projects/{project_id}")

    def upload_documents(
        self, project_id: str, files: List[Tuple[str, bytes]]
    ) -> Dict[str, Any]:
        multipart = [("files", (name, data, "application/octet-stream")) for name, data in files]
        return self._request("POST", f"/api/projects/{project_id}/documents", files=multipart)

    def remove_document(self, project_id: str, filename: str) -> Dict[str, Any]:
        return self._request("DELETE", f"/api/projects/{project_id}/documents/{filename}")

    def run_intake(self, project_id: str) -> Dict[str, Any]:
        return self._request("POST", f"/api/projects/{project_id}/intake")

    def submit_clarifications(
        self, project_id: str, answers: List[Dict[str, str]]
    ) -> Dict[str, Any]:
        return self._request(
            "POST", f"/api/projects/{project_id}/clarifications", json={"answers": answers}
        )

    def update_requirements(
        self, project_id: str, requirements: Dict[str, Any]
    ) -> Dict[str, Any]:
        return self._request("PUT", f"/api/projects/{project_id}/requirements", json=requirements)

    def build_agent(
        self, project_id: str, enable_prompt_tournament: bool = False
    ) -> Dict[str, Any]:
        return self._request(
            "POST",
            f"/api/projects/{project_id}/build",
            json={"enable_prompt_tournament": enable_prompt_tournament},
        )

    def compare_baseline(
        self, project_id: str, baseline_name: str, baseline_system_prompt: str
    ) -> Dict[str, Any]:
        return self._request(
            "POST",
            f"/api/projects/{project_id}/baseline-compare",
            json={
                "baseline_name": baseline_name,
                "baseline_system_prompt": baseline_system_prompt,
            },
        )

    def regression_test(self, project_id: str) -> Dict[str, Any]:
        return self._request("POST", f"/api/projects/{project_id}/regression-test")

    def chat(self, project_id: str, message: str) -> Dict[str, Any]:
        return self._request("POST", f"/api/projects/{project_id}/chat", json={"message": message})

    def clear_chat(self, project_id: str) -> Dict[str, Any]:
        return self._request("DELETE", f"/api/projects/{project_id}/chat")

    def export_markdown(self, project_id: str) -> str:
        return self._request("GET", f"/api/projects/{project_id}/export/markdown")
