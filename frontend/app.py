
"""
=========================================================
Aloo Sahayak 2.0
Frontend Application Entry Point
=========================================================

Responsibilities:

- Initialize the Streamlit application.
- Initialize application session state.
- Initialize the multilingual UI.
- Initialize the application theme.
- Maintain authentication-aware routing.
- Render the shared authenticated layout.
- Load application pages safely.
- Maintain backward compatibility with existing frontend modules.
- Synchronize the global UI language with legacy language variables.
- Keep the AI answer language independent from the UI language.

Multilingual Architecture:

UI Language:
    SESSION_KEYS["language"]
        |
        v
    utils.i18n
        |
        v
    frontend/locales/*.json

Answer Language:
    SESSION_KEYS["answer_language"]
        |
        v
    AI / Backend generation

Important:
    UI language and AI answer language are separate settings.
    Changing the UI language must not unexpectedly overwrite
    an independently selected answer language.

=========================================================
"""

from __future__ import annotations

from importlib import import_module
from typing import Callable, Optional, Any

import streamlit as st


# ==========================================================
# COMPONENTS
# ==========================================================

from components.footer import render_footer
from components.navbar import render_navbar
from components.sidebar import render_sidebar
from components.language_selector import render_language_selector


# ==========================================================
# CONSTANTS
# ==========================================================

from utils.constants import (
    APP_NAME,
    DEFAULT_LANGUAGE,
    LANGUAGES,
    PAGES,
    SESSION_KEYS,
)


# ==========================================================
# SESSION MANAGEMENT
# ==========================================================

from utils.session import (
    get_current_page,
    initialize_session,
    is_logged_in,
    navigate,
)


# ==========================================================
# THEME
# ==========================================================

from utils.theme import (
    configure_page,
    initialize_theme,
)


# ==========================================================
# INTERNATIONALIZATION
# ==========================================================

from utils.i18n import (
    initialize_i18n,
    get_current_language,
    get_current_language_code,
    get_current_locale,
    set_current_language,
    get_available_languages,
    t,
)


# ==========================================================
# PAGE ROUTES
# ==========================================================

PAGE_ROUTES = {

    # ------------------------------------------------------
    # PUBLIC PAGES
    # ------------------------------------------------------

    PAGES["signup"]:
        "views.signup",

    PAGES["login"]:
        "views.login",

    PAGES["forgot_password"]:
        "views.forgot_password",


    # ------------------------------------------------------
    # AUTHENTICATED PAGES
    # ------------------------------------------------------

    PAGES["home"]:
        "views.home",

    PAGES["search"]:
        "views.search_mode",


    # ------------------------------------------------------
    # DIAGNOSIS PAGE
    #
    # Supports both filenames for backward compatibility.
    #
    # Preferred:
    #     views.diagnostic_mode
    #
    # Fallback:
    #     views.diagnosis
    #
    # Do not remove this fallback unless the old module
    # has been confirmed to be unused.
    # ------------------------------------------------------

    PAGES["diagnostic"]: (
        "views.diagnostic_mode",
        "views.diagnosis",
    ),


    # ------------------------------------------------------
    # OTHER AUTHENTICATED PAGES
    # ------------------------------------------------------

    PAGES["history"]:
        "views.history",

    PAGES["profile"]:
        "views.profile",

    PAGES["settings"]:
        "views.settings",
}


# ==========================================================
# PUBLIC PAGES
# ==========================================================

PUBLIC_PAGES = {

    PAGES["signup"],

    PAGES["login"],

    PAGES["forgot_password"],
}


# ==========================================================
# DEFAULT ROUTES
# ==========================================================

DEFAULT_PUBLIC_PAGE = PAGES["login"]

DEFAULT_PRIVATE_PAGE = PAGES["home"]


# ==========================================================
# SESSION KEY HELPERS
# ==========================================================

def _get_session_key(
    logical_name: str,
    fallback: Optional[str] = None,
) -> str:
    """
    Resolve a logical session key through SESSION_KEYS.

    This allows the application to use the centralized
    session-key configuration without assuming that the
    actual Streamlit key is identical to its logical name.
    """

    if fallback is None:
        fallback = logical_name

    return str(
        SESSION_KEYS.get(
            logical_name,
            fallback,
        )
    )


def _get_ui_language_session_key() -> str:
    """
    Return the actual Streamlit session key for UI language.
    """

    return _get_session_key("language", "language")


def _get_answer_language_session_key() -> str:
    """
    Return the actual Streamlit session key for answer language.
    """

    return _get_session_key(
        "answer_language",
        "answer_language",
    )


# ==========================================================
# LANGUAGE VALIDATION HELPERS
# ==========================================================

def _get_supported_language_values() -> set[str]:
    """
    Collect configured language names and locale codes.

    This supports different LANGUAGES dictionary formats:

        {
            "English": "en",
            "Hindi": "hi"
        }

    or:

        {
            "en": "English",
            "hi": "Hindi"
        }

    It also includes the languages whose locale JSON
    files are available.
    """

    supported: set[str] = set()

    if isinstance(LANGUAGES, dict):

        for key, value in LANGUAGES.items():

            if key is not None:
                supported.add(str(key).strip().casefold())

            if value is not None:
                supported.add(str(value).strip().casefold())

    elif isinstance(LANGUAGES, (list, tuple, set)):

        for value in LANGUAGES:

            if value is not None:
                supported.add(str(value).strip().casefold())

    # Include available locale codes.
    try:

        available_languages = get_available_languages()

        if isinstance(available_languages, dict):

            for display_name, locale_code in available_languages.items():

                supported.add(
                    str(display_name).strip().casefold()
                )

                supported.add(
                    str(locale_code).strip().casefold()
                )

    except Exception:
        # The locale files may not be available during
        # initial development. LANGUAGES remains the fallback.
        pass

    # Ensure English is always a valid fallback.
    supported.add("en")
    supported.add("english")

    return supported


def _is_supported_language(language: Any) -> bool:
    """
    Check whether a language name or locale code is supported.
    """

    if language is None:
        return False

    language_value = str(language).strip().casefold()

    if not language_value:
        return False

    supported_languages = _get_supported_language_values()

    return language_value in supported_languages


def _normalize_ui_language(language: Any) -> str:
    """
    Normalize UI language into a locale code.

    Examples:

        English -> en
        Hindi   -> hi
        Bengali -> bn
        en      -> en
        hi      -> hi

    The central i18n utility performs the actual normalization.
    """

    if language is None or not str(language).strip():
        language = DEFAULT_LANGUAGE

    try:

        # set_current_language() normalizes language names
        # and locale codes through the central i18n utility.
        set_current_language(
            str(language).strip()
        )

        return get_current_locale()

    except (ValueError, TypeError):

        # Safe fallback.
        set_current_language("en")

        return "en"


# ==========================================================
# LANGUAGE INITIALIZATION
# ==========================================================

def initialize_language_state() -> None:
    """
    Initialize multilingual session variables.

    UI Language:
        SESSION_KEYS["language"]

    Answer Language:
        SESSION_KEYS["answer_language"]

    The UI language controls:

        - Navigation
        - Page headings
        - Buttons
        - Form labels
        - Messages
        - Diagnostic UI labels
        - Common application text

    The answer language controls:

        - AI-generated responses
        - Backend answer generation
        - Search Mode response language

    Backward compatibility:

        - form_language
        - diagnosis_form_language

    These legacy variables are retained because older
    diagnostic modules may still depend on them.
    """

    # ------------------------------------------------------
    # RESOLVE SESSION KEYS
    # ------------------------------------------------------

    ui_language_key = _get_ui_language_session_key()

    answer_language_key = _get_answer_language_session_key()


    # ------------------------------------------------------
    # INITIALIZE UI LANGUAGE
    # ------------------------------------------------------

    if ui_language_key not in st.session_state:

        st.session_state[ui_language_key] = DEFAULT_LANGUAGE

    current_language = st.session_state.get(
        ui_language_key,
        DEFAULT_LANGUAGE,
    )

    if not current_language:

        current_language = DEFAULT_LANGUAGE

        st.session_state[ui_language_key] = current_language


    # ------------------------------------------------------
    # INITIALIZE ANSWER LANGUAGE
    #
    # The initial answer language follows the configured
    # default application language.
    #
    # Once created, it remains independent of the UI language.
    # ------------------------------------------------------

    if answer_language_key not in st.session_state:

        st.session_state[answer_language_key] = DEFAULT_LANGUAGE

    answer_language = st.session_state.get(
        answer_language_key,
        DEFAULT_LANGUAGE,
    )

    if not answer_language:

        st.session_state[answer_language_key] = DEFAULT_LANGUAGE


    # ------------------------------------------------------
    # BACKWARD COMPATIBILITY
    #
    # Older diagnostic modules may use:
    #
    #     form_language
    #     diagnosis_form_language
    #
    # Initialize these only when they do not already exist.
    #
    # Do not overwrite an existing value here.
    # Synchronization is handled separately.
    # ------------------------------------------------------

    if "form_language" not in st.session_state:

        st.session_state["form_language"] = current_language


    if "diagnosis_form_language" not in st.session_state:

        st.session_state["diagnosis_form_language"] = current_language


# ==========================================================
# LANGUAGE SYNCHRONIZATION
# ==========================================================

def synchronize_language_state() -> None:
    """
    Synchronize legacy language variables with the centralized
    multilingual translation system.

    The new i18n utility stores locale codes:

        en
        hi
        bn

    Older modules may still use display names:

        English
        Hindi
        Bengali

    This function handles both formats.

    Important:
        The answer language is not automatically overwritten
        when the UI language changes.
    """

    ui_language_key = _get_ui_language_session_key()

    answer_language_key = _get_answer_language_session_key()


    # ------------------------------------------------------
    # READ CURRENT UI LANGUAGE
    # ------------------------------------------------------

    ui_language = st.session_state.get(
        ui_language_key,
        DEFAULT_LANGUAGE,
    )


    # ------------------------------------------------------
    # VALIDATE UI LANGUAGE
    # ------------------------------------------------------

    if not _is_supported_language(ui_language):

        ui_language = DEFAULT_LANGUAGE

        st.session_state[ui_language_key] = ui_language


    # ------------------------------------------------------
    # NORMALIZE UI LANGUAGE
    #
    # The central i18n utility resolves both display names
    # and locale codes.
    # ------------------------------------------------------

    normalized_ui_language = _normalize_ui_language(
        ui_language
    )

    st.session_state[ui_language_key] = normalized_ui_language


    # ------------------------------------------------------
    # READ CURRENT LOCALE FROM CENTRAL I18N
    # ------------------------------------------------------

    current_locale = get_current_language_code()


    # ------------------------------------------------------
    # SYNCHRONIZE LEGACY FORM LANGUAGE
    #
    # These variables are maintained for older frontend
    # modules that have not yet migrated to utils.i18n.
    # ------------------------------------------------------

    st.session_state["form_language"] = current_locale

    st.session_state["diagnosis_form_language"] = current_locale


    # ------------------------------------------------------
    # VALIDATE ANSWER LANGUAGE
    #
    # Answer language is independent from the UI language.
    # Do not replace a valid answer-language preference.
    # ------------------------------------------------------

    answer_language = st.session_state.get(
        answer_language_key,
        current_locale,
    )

    if not _is_supported_language(answer_language):

        st.session_state[answer_language_key] = current_locale


# ==========================================================
# APPLICATION INITIALIZATION
# ==========================================================

def initialize_application() -> None:
    """
    Initialize the complete frontend application.

    The initialization order is important.

    1. Streamlit page configuration
    2. Session initialization
    3. Theme initialization
    4. Language session initialization
    5. Translation engine initialization
    6. Legacy language synchronization

    Do not move configure_page() below other Streamlit
    commands because Streamlit requires page configuration
    before other page-level Streamlit operations.
    """

    # ------------------------------------------------------
    # 1. STREAMLIT PAGE CONFIGURATION
    # ------------------------------------------------------

    configure_page()


    # ------------------------------------------------------
    # 2. SESSION INITIALIZATION
    # ------------------------------------------------------

    initialize_session()


    # ------------------------------------------------------
    # 3. THEME INITIALIZATION
    #
    # Loads the currently selected light/dark theme.
    # ------------------------------------------------------

    initialize_theme()


    # ------------------------------------------------------
    # 4. LANGUAGE SESSION INITIALIZATION
    # ------------------------------------------------------

    initialize_language_state()


    # ------------------------------------------------------
    # 5. TRANSLATION ENGINE INITIALIZATION
    #
    # Initializes the selected locale for utils.i18n.
    # ------------------------------------------------------

    initialize_i18n()


    # ------------------------------------------------------
    # 6. LEGACY LANGUAGE SYNCHRONIZATION
    #
    # Keeps old diagnostic language variables compatible.
    # ------------------------------------------------------

    synchronize_language_state()


# ==========================================================
# ROUTE VALIDATION
# ==========================================================

def get_valid_page() -> str:
    """
    Return a valid page according to:

        - Current route
        - Authentication state
        - Public/private page permissions

    Routing rules:

        Unauthenticated user:
            Can access signup, login and forgot password.

        Authenticated user:
            Can access home, search, diagnostic,
            history, profile and settings.

        Invalid route:
            Redirect to the appropriate default page.
    """

    current_page = get_current_page()

    authenticated = is_logged_in()


    # ------------------------------------------------------
    # INVALID PAGE
    # ------------------------------------------------------

    if current_page not in PAGE_ROUTES:

        if authenticated:

            return DEFAULT_PRIVATE_PAGE

        return DEFAULT_PUBLIC_PAGE


    # ------------------------------------------------------
    # USER NOT LOGGED IN
    #
    # Prevent unauthenticated users from accessing
    # authenticated application pages.
    # ------------------------------------------------------

    if (
        not authenticated
        and current_page not in PUBLIC_PAGES
    ):

        return DEFAULT_PUBLIC_PAGE


    # ------------------------------------------------------
    # USER LOGGED IN
    #
    # Prevent authenticated users from returning to
    # login, signup and forgot-password pages.
    # ------------------------------------------------------

    if (
        authenticated
        and current_page in PUBLIC_PAGES
    ):

        return DEFAULT_PRIVATE_PAGE


    # ------------------------------------------------------
    # VALID PAGE
    # ------------------------------------------------------

    return current_page


# ==========================================================
# NORMALIZE ROUTE
# ==========================================================

def normalize_route() -> str:
    """
    Correct invalid or unauthorized routes.

    Uses the existing navigate() helper so that the
    application's navigation state remains centralized.
    """

    current_page = get_current_page()

    valid_page = get_valid_page()


    # ------------------------------------------------------
    # UPDATE ROUTE WHEN NECESSARY
    # ------------------------------------------------------

    if current_page != valid_page:

        navigate(valid_page)


    return valid_page


# ==========================================================
# PAGE LOADING
# ==========================================================

def load_page_renderer(
    page: str,
) -> Optional[Callable]:
    """
    Load a page module and return its render_page() function.

    Supports multiple module paths for backward compatibility.

    Example:

        PAGES["diagnostic"]

    can load either:

        views.diagnostic_mode

    OR:

        views.diagnosis

    The function distinguishes between:

        1. A page module that does not exist.
        2. A dependency missing inside an existing page module.

    If the page module itself does not exist, the next
    compatible module path is attempted.

    If an internal dependency is missing, the actual error
    is raised instead of silently hiding the problem.
    """

    module_config = PAGE_ROUTES.get(page)


    # ------------------------------------------------------
    # INVALID PAGE CONFIGURATION
    # ------------------------------------------------------

    if module_config is None:

        return None


    # ------------------------------------------------------
    # NORMALIZE MODULE CONFIGURATION
    # ------------------------------------------------------

    if isinstance(module_config, str):

        module_paths = [
            module_config,
        ]

    else:

        module_paths = list(
            module_config
        )


    # ------------------------------------------------------
    # TRY EACH MODULE PATH
    # ------------------------------------------------------

    for module_path in module_paths:

        try:

            page_module = import_module(
                module_path
            )


        except ModuleNotFoundError as error:

            # --------------------------------------------------
            # REQUESTED PAGE MODULE DOES NOT EXIST
            #
            # Try the next compatible module path.
            # --------------------------------------------------

            missing_module = error.name or ""

            if (
                missing_module == module_path
                or module_path.startswith(missing_module + ".")
            ):

                continue


            # --------------------------------------------------
            # INTERNAL DEPENDENCY IS MISSING
            #
            # Example:
            #
            # views.diagnostic_mode exists,
            # but one of its imported dependencies does not.
            #
            # Raise the original error so the problem is visible.
            # --------------------------------------------------

            raise


        # ------------------------------------------------------
        # FIND render_page()
        # ------------------------------------------------------

        renderer = getattr(
            page_module,
            "render_page",
            None,
        )


        # ------------------------------------------------------
        # VALIDATE RENDER FUNCTION
        # ------------------------------------------------------

        if callable(renderer):

            return renderer


        # ------------------------------------------------------
        # MODULE EXISTS BUT DOES NOT EXPOSE render_page()
        #
        # If another compatible module path exists, try it.
        # Otherwise the function returns None.
        # ------------------------------------------------------


    # ------------------------------------------------------
    # NO VALID PAGE RENDERER FOUND
    # ------------------------------------------------------

    return None


# ==========================================================
# AUTHENTICATED LAYOUT
# ==========================================================

def render_authenticated_layout() -> None:
    """
    Render the shared layout visible on authenticated pages.

    Layout:

        Navbar
        Sidebar

        Page Content

        Footer

    Navbar:
        - Application logo
        - Application title
        - Language selector
        - Theme toggle
        - Notifications
        - Profile

    Sidebar:
        - Home
        - Search Mode
        - Disease Diagnosis
        - New Chat
        - Refresh
        - Chat History
        - Language selector
        - Voice control
        - Settings
        - Logout

    The actual component implementations remain in their
    respective components/*.py files.

    Do not duplicate their buttons or session logic here.
    """

    # ------------------------------------------------------
    # NAVBAR
    # ------------------------------------------------------

    render_navbar()


    # ------------------------------------------------------
    # SIDEBAR
    # ------------------------------------------------------

    render_sidebar()


# ==========================================================
# PAGE CONTENT
# ==========================================================

def render_page_content(
    page: str,
) -> None:
    """
    Load and render the selected page.

    This function does not implement page-specific features.
    Those remain inside the individual views.

    Examples:

        views.home
        views.search_mode
        views.diagnostic_mode
        views.history
        views.profile
        views.settings
    """

    # ------------------------------------------------------
    # LOAD PAGE RENDERER
    # ------------------------------------------------------

    renderer = load_page_renderer(
        page
    )


    # ------------------------------------------------------
    # PAGE NOT AVAILABLE
    # ------------------------------------------------------

    if renderer is None:


        # --------------------------------------------------
        # DIAGNOSIS SPECIAL ERROR
        # --------------------------------------------------

        if page == PAGES["diagnostic"]:

            st.error(

                t(
                    "errors.diagnosis_page_not_available",

                    default=(
                        "Disease Diagnosis could not be loaded. "
                        "Please check the diagnostic page configuration."
                    ),
                )

            )


        # --------------------------------------------------
        # GENERAL PAGE ERROR
        # --------------------------------------------------

        else:

            st.info(

                t(
                    "errors.page_not_available",

                    default=(
                        "This page is not available yet."
                    ),
                )

            )


        return


    # ------------------------------------------------------
    # RENDER PAGE
    # ------------------------------------------------------

    try:

        renderer()


    except Exception as error:


        # --------------------------------------------------
        # USER-FRIENDLY ERROR MESSAGE
        # --------------------------------------------------

        st.error(

            t(
                "errors.page_display_failed",

                default=(
                    "The page could not be displayed."
                ),
            )

        )


        # --------------------------------------------------
        # DEVELOPMENT DEBUGGING
        #
        # Keep the original exception visible during testing.
        #
        # This helps identify:
        # - Missing imports
        # - Invalid function arguments
        # - Missing session-state keys
        # - API integration errors
        # - Component rendering errors
        #
        # Do not silently suppress the original exception.
        # --------------------------------------------------

        st.exception(error)


# ==========================================================
# APPLICATION MAIN
# ==========================================================

def main() -> None:
    """
    Run the Aloo Sahayak frontend application.

    Main execution flow:

        1. Initialize application.
        2. Normalize the current route.
        3. Check authentication.
        4. Render shared authenticated layout.
        5. Render selected page.
        6. Render footer.

    The application continues to use the existing
    authentication and navigation helpers.
    """

    # ------------------------------------------------------
    # 1. INITIALIZE APPLICATION
    # ------------------------------------------------------

    initialize_application()


    # ------------------------------------------------------
    # 2. NORMALIZE ROUTE
    # ------------------------------------------------------

    current_page = normalize_route()


    # ------------------------------------------------------
    # 3. AUTHENTICATION STATE
    # ------------------------------------------------------

    authenticated = is_logged_in()


    # ------------------------------------------------------
    # 4. SHARED AUTHENTICATED LAYOUT
    #
    # Public pages do not render the authenticated navbar
    # or sidebar.
    # ------------------------------------------------------

    if authenticated:

        render_authenticated_layout()

    else:

        # Public pages do not render the authenticated navbar.
        # Provide the same global language selector on login,
        # signup and password-recovery pages.
        render_language_selector(location="public_page")


    # ------------------------------------------------------
    # 5. PAGE CONTENT
    # ------------------------------------------------------

    render_page_content(
        current_page,
    )


    # ------------------------------------------------------
    # 6. FOOTER
    #
    # Retain the existing shared footer behavior.
    # ------------------------------------------------------

    render_footer()


# ==========================================================
# ENTRY POINT
# ==========================================================

if __name__ == "__main__":

    main()
