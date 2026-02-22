"""Simple token-based authentication for the admin UI.

Uses sqladmin's AuthenticationBackend. The admin password is set via
ADMIN_SECRET_KEY in .env. This is not suitable for multi-user prod auth —
add OAuth or LDAP for enterprise deployments.
"""
import secrets

from sqladmin.authentication import AuthenticationBackend
from starlette.requests import Request
from starlette.responses import RedirectResponse

from app.core.config import settings


class AdminAuth(AuthenticationBackend):
    async def login(self, request: Request) -> bool:
        form = await request.form()
        username = form.get("username", "")
        password = form.get("password", "")

        if (
            secrets.compare_digest(str(username), settings.ADMIN_USERNAME)
            and secrets.compare_digest(str(password), settings.ADMIN_SECRET_KEY)
        ):
            request.session.update({"admin_authenticated": "true"})
            return True
        return False

    async def logout(self, request: Request) -> bool:
        request.session.clear()
        return True

    async def authenticate(self, request: Request) -> bool:
        return request.session.get("admin_authenticated") == "true"
