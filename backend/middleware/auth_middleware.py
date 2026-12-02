from fastapi import Request

from fastapi.responses import JSONResponse

from backend.auth.jwt_handler import (
    verify_token
)


# Public Routes
PUBLIC_ROUTES = [

    "/",

    "/docs",

    "/redoc",

    "/openapi.json",

    "/favicon.ico",

    "/login",

    "/verify-login-otp",

    "/signup",

    "/api/health",

    "/verify-signup-otp",

    "/refresh-token",

    "/api/docs",

    "/api/redoc",

    "/api/openapi.json"
]


async def auth_middleware(
    request: Request,
    call_next
):

    request_path = request.url.path

    # Allow CORS preflight requests
    if request.method == "OPTIONS":

        response = await call_next(request)

        return response

    # Allow public routes
    if request_path in PUBLIC_ROUTES:

        response = await call_next(request)

        return response

    # Skip static/swagger assets
    if request_path.startswith("/docs"):

        response = await call_next(request)

        return response

    if request_path.startswith("/redoc"):

        response = await call_next(request)

        return response

    if request_path.startswith("/openapi"):

        response = await call_next(request)

        return response

    # Get Authorization Header
    auth_header = request.headers.get(
        "Authorization"
    )

    # Missing Token
    if not auth_header:

        return JSONResponse(
            status_code=401,
            content={
                "success": False,
                "message": "Authorization Token Missing"
            }
        )

    # Invalid Format
    if not auth_header.startswith("Bearer "):

        return JSONResponse(
            status_code=401,
            content={
                "success": False,
                "message": "Invalid Authorization Format"
            }
        )

    # Extract JWT
    token = auth_header.replace(
        "Bearer ",
        ""
    )

    # Verify Token
    payload = verify_token(token)

    if payload is None:

        return JSONResponse(
            status_code=401,
            content={
                "success": False,
                "message": "Invalid or Expired Token"
            }
        )

    # Store user in request state
    request.state.user = {
        "email": payload.get("sub"),
        "user_id": payload.get("user_id")
    }

    # Continue request
    response = await call_next(request)

    return response