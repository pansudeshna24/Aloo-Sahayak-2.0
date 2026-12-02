"""
=========================================================
Aloo Sahayak 2.0
Multilingual Virtual Keyboard Utility
=========================================================

Provides a reusable on-screen virtual keyboard for
regional language input.

Supported languages:
- English
- Hindi
- Bengali
- Marathi
- Gujarati
- Tamil
- Telugu
- Kannada
- Malayalam
- Punjabi

Author  : Sudeshna Pan
Project : AI Powered Potato Disease & Pest Management System
=========================================================
"""

from __future__ import annotations

from typing import Dict, List, Optional

import streamlit as st


# =========================================================
# LANGUAGE KEYBOARDS
# =========================================================

KEYBOARD_LAYOUTS: Dict[str, List[List[str]]] = {

    # -----------------------------------------------------
    # ENGLISH
    # -----------------------------------------------------
    "English": [
        [
            "q", "w", "e", "r", "t",
            "y", "u", "i", "o", "p",
        ],
        [
            "a", "s", "d", "f", "g",
            "h", "j", "k", "l",
        ],
        [
            "z", "x", "c", "v", "b",
            "n", "m",
        ],
    ],

    # -----------------------------------------------------
    # HINDI
    # -----------------------------------------------------
    "हिंदी": [
        [
            "क", "ख", "ग", "घ", "ङ",
            "च", "छ", "ज", "झ", "ञ",
        ],
        [
            "ट", "ठ", "ड", "ढ", "ण",
            "त", "थ", "द", "ध", "न",
        ],
        [
            "प", "फ", "ब", "भ", "म",
            "य", "र", "ल", "व",
        ],
        [
            "श", "ष", "स", "ह",
            "ा", "ि", "ी", "ु", "ू",
        ],
        [
            "े", "ै", "ो", "ौ",
            "ं", "ः", "ँ",
        ],
    ],

    # -----------------------------------------------------
    # BENGALI
    # -----------------------------------------------------
    "বাংলা": [
        [
            "ক", "খ", "গ", "ঘ", "ঙ",
            "চ", "ছ", "জ", "ঝ", "ঞ",
        ],
        [
            "ট", "ঠ", "ড", "ঢ", "ণ",
            "ত", "থ", "দ", "ধ", "ন",
        ],
        [
            "প", "ফ", "ব", "ভ", "ম",
            "য", "র", "ল", "শ",
        ],
        [
            "স", "হ",
            "া", "ি", "ী", "ু", "ূ",
        ],
        [
            "ে", "ৈ", "ো", "ৌ",
            "ং", "ঃ", "ঁ",
        ],
    ],

    # -----------------------------------------------------
    # MARATHI
    # -----------------------------------------------------
    "मराठी": [
        [
            "क", "ख", "ग", "घ", "ङ",
            "च", "छ", "ज", "झ", "ञ",
        ],
        [
            "ट", "ठ", "ड", "ढ", "ण",
            "त", "थ", "द", "ध", "न",
        ],
        [
            "प", "फ", "ब", "भ", "म",
            "य", "र", "ल", "व",
        ],
        [
            "श", "ष", "स", "ह",
            "ळ", "क्ष", "ज्ञ",
        ],
        [
            "ा", "ि", "ी", "ु", "ू",
            "े", "ै", "ो", "ौ",
        ],
    ],

    # -----------------------------------------------------
    # GUJARATI
    # -----------------------------------------------------
    "ગુજરાતી": [
        [
            "ક", "ખ", "ગ", "ઘ", "ઙ",
            "ચ", "છ", "જ", "ઝ", "ઞ",
        ],
        [
            "ટ", "ઠ", "ડ", "ઢ", "ણ",
            "ત", "થ", "દ", "ધ", "ન",
        ],
        [
            "પ", "ફ", "બ", "ભ", "મ",
            "ય", "ર", "લ", "વ",
        ],
        [
            "શ", "ષ", "સ", "હ",
            "ળ",
        ],
        [
            "ા", "િ", "ી", "ુ", "ૂ",
            "ે", "ૈ", "ો", "ૌ",
        ],
    ],

    # -----------------------------------------------------
    # TAMIL
    # -----------------------------------------------------
    "தமிழ்": [
        [
            "அ", "ஆ", "இ", "ஈ",
            "உ", "ஊ", "எ", "ஏ",
        ],
        [
            "ஐ", "ஒ", "ஓ", "ஔ",
        ],
        [
            "க", "ங", "ச", "ஞ",
            "ட", "ண", "த", "ந",
        ],
        [
            "ப", "ம", "ய", "ர",
            "ல", "வ", "ழ", "ள",
        ],
        [
            "ற", "ன", "ா", "ி",
            "ீ", "ு", "ூ", "ே",
        ],
    ],

    # -----------------------------------------------------
    # TELUGU
    # -----------------------------------------------------
    "తెలుగు": [
        [
            "అ", "ఆ", "ఇ", "ఈ",
            "ఉ", "ఊ", "ఎ", "ఏ",
        ],
        [
            "ఐ", "ఒ", "ఓ", "ఔ",
        ],
        [
            "క", "ఖ", "గ", "ఘ",
            "చ", "ఛ", "జ", "ఝ",
        ],
        [
            "ట", "ఠ", "డ", "ఢ",
            "త", "థ", "ద", "ధ",
        ],
        [
            "ప", "ఫ", "బ", "భ",
            "మ", "య", "ర", "ల",
        ],
        [
            "వ", "శ", "స", "హ",
        ],
    ],

    # -----------------------------------------------------
    # KANNADA
    # -----------------------------------------------------
    "ಕನ್ನಡ": [
        [
            "ಅ", "ಆ", "ಇ", "ಈ",
            "ಉ", "ಊ", "ಎ", "ಏ",
        ],
        [
            "ಐ", "ಒ", "ಓ", "ಔ",
        ],
        [
            "ಕ", "ಖ", "ಗ", "ಘ",
            "ಚ", "ಛ", "ಜ", "ಝ",
        ],
        [
            "ಟ", "ಠ", "ಡ", "ಢ",
            "ತ", "ಥ", "ದ", "ಧ",
        ],
        [
            "ಪ", "ಫ", "ಬ", "ಭ",
            "ಮ", "ಯ", "ರ", "ಲ",
        ],
        [
            "ವ", "ಶ", "ಷ", "ಸ",
            "ಹ",
        ],
    ],

    # -----------------------------------------------------
    # MALAYALAM
    # -----------------------------------------------------
    "മലയാളം": [
        [
            "അ", "ആ", "ഇ", "ഈ",
            "ഉ", "ഊ", "എ", "ഏ",
        ],
        [
            "ഐ", "ഒ", "ഓ", "ഔ",
        ],
        [
            "ക", "ഖ", "ഗ", "ഘ",
            "ച", "ഛ", "ജ", "ഝ",
        ],
        [
            "ട", "ഠ", "ഡ", "ഢ",
            "ത", "ഥ", "ദ", "ധ",
        ],
        [
            "പ", "ഫ", "ബ", "ഭ",
            "മ", "യ", "ര", "ല",
        ],
        [
            "വ", "ശ", "ഷ", "സ",
            "ഹ",
        ],
    ],

    # -----------------------------------------------------
    # PUNJABI
    # -----------------------------------------------------
    "ਪੰਜਾਬੀ": [
        [
            "ਕ", "ਖ", "ਗ", "ਘ", "ਙ",
            "ਚ", "ਛ", "ਜ", "ਝ", "ਞ",
        ],
        [
            "ਟ", "ਠ", "ਡ", "ਢ", "ਣ",
            "ਤ", "ਥ", "ਦ", "ਧ", "ਨ",
        ],
        [
            "ਪ", "ਫ", "ਬ", "ਭ", "ਮ",
            "ਯ", "ਰ", "ਲ", "ਵ",
        ],
        [
            "ਸ਼", "ਸ", "ਹ",
            "ਾ", "ਿ", "ੀ", "ੁ", "ੂ",
        ],
        [
            "ੇ", "ੈ", "ੋ", "ੌ",
            "ਂ", "ੰ",
        ],
    ],
}


# =========================================================
# LANGUAGE NAME NORMALIZATION
# =========================================================

LANGUAGE_ALIASES = {

    "en": "English",
    "english": "English",
    "English": "English",

    "hi": "हिंदी",
    "hindi": "हिंदी",
    "Hindi": "हिंदी",
    "हिंदी": "हिंदी",

    "bn": "বাংলা",
    "bengali": "বাংলা",
    "Bengali": "বাংলা",
    "বাংলা": "বাংলা",

    "mr": "मराठी",
    "marathi": "मराठी",
    "Marathi": "मराठी",
    "मराठी": "मराठी",

    "gu": "ગુજરાતી",
    "gujarati": "ગુજરાતી",
    "Gujarati": "ગુજરાતી",
    "ગુજરાતી": "ગુજરાતી",

    "ta": "தமிழ்",
    "tamil": "தமிழ்",
    "Tamil": "தமிழ்",
    "தமிழ்": "தமிழ்",

    "te": "తెలుగు",
    "telugu": "తెలుగు",
    "Telugu": "తెలుగు",
    "తెలుగు": "తెలుగు",

    "kn": "ಕನ್ನಡ",
    "kannada": "ಕನ್ನಡ",
    "Kannada": "ಕನ್ನಡ",
    "ಕನ್ನಡ": "ಕನ್ನಡ",

    "ml": "മലയാളം",
    "malayalam": "മലയാളം",
    "Malayalam": "മലയാളം",
    "മലയാളം": "മലയാളം",

    "pa": "ਪੰਜਾਬੀ",
    "punjabi": "ਪੰਜਾਬੀ",
    "Punjabi": "ਪੰਜਾਬੀ",
    "ਪੰਜਾਬੀ": "ਪੰਜਾਬੀ",
}


# =========================================================
# NORMALIZE LANGUAGE
# =========================================================

def normalize_keyboard_language(language: Optional[str]) -> str:
    """
    Normalize language names/codes into a keyboard layout name.
    """

    if not language:
        return "English"

    language_string = str(language).strip()

    if language_string in LANGUAGE_ALIASES:
        return LANGUAGE_ALIASES[language_string]

    language_lower = language_string.lower()

    if language_lower in LANGUAGE_ALIASES:
        return LANGUAGE_ALIASES[language_lower]

    return "English"


# =========================================================
# SESSION STATE INITIALIZATION
# =========================================================

def initialize_virtual_keyboard_state(
    value_key: str,
    default_value: str = "",
) -> None:
    """
    Initialize session-state value for a virtual keyboard input.
    """

    if value_key not in st.session_state:
        st.session_state[value_key] = default_value


# =========================================================
# APPEND CHARACTER
# =========================================================

def append_virtual_character(
    value_key: str,
    character: str,
) -> None:
    """
    Append a character to the target input value.
    """

    current_value = str(
        st.session_state.get(value_key, "")
    )

    st.session_state[value_key] = (
        current_value + character
    )


# =========================================================
# REMOVE LAST CHARACTER
# =========================================================

def remove_last_character(
    value_key: str,
) -> None:
    """
    Remove the last character from the target input.
    """

    current_value = str(
        st.session_state.get(value_key, "")
    )

    if current_value:
        st.session_state[value_key] = current_value[:-1]


# =========================================================
# ADD SPACE
# =========================================================

def add_space(
    value_key: str,
) -> None:
    """
    Add a space to the target input.
    """

    append_virtual_character(
        value_key,
        " ",
    )


# =========================================================
# CLEAR INPUT
# =========================================================

def clear_virtual_input(
    value_key: str,
) -> None:
    """
    Clear the target input.
    """

    st.session_state[value_key] = ""


# =========================================================
# RENDER VIRTUAL KEYBOARD
# =========================================================

def render_virtual_keyboard(
    value_key: str,
    language: str = "English",
    key_prefix: Optional[str] = None,
    show_title: bool = True,
    compact: bool = False,
) -> str:
    """
    Render a multilingual virtual keyboard.

    Parameters
    ----------
    value_key:
        Session-state key containing the target text.

    language:
        Selected input language.

    key_prefix:
        Unique prefix for Streamlit widget keys.

    show_title:
        Whether to show the keyboard title.

    compact:
        Use smaller layout when True.

    Returns
    -------
    str
        Current text value.
    """

    initialize_virtual_keyboard_state(
        value_key=value_key,
    )

    normalized_language = normalize_keyboard_language(
        language
    )

    layout = KEYBOARD_LAYOUTS.get(
        normalized_language,
        KEYBOARD_LAYOUTS["English"],
    )

    if key_prefix is None:
        key_prefix = (
            f"virtual_keyboard_{value_key}"
        )

    # -----------------------------------------------------
    # TITLE
    # -----------------------------------------------------

    if show_title:

        title = (
            "⌨️ Virtual Keyboard"
            if normalized_language == "English"
            else "⌨️ वर्चुअल कीबोर्ड"
        )

        if compact:

            st.caption(
                title
            )

        else:

            st.markdown(
                f"#### {title}"
            )

    # -----------------------------------------------------
    # KEYBOARD ROWS
    # -----------------------------------------------------

    for row_index, row in enumerate(layout):

        if not row:
            continue

        columns = st.columns(
            len(row),
            gap="small",
        )

        for column_index, character in enumerate(row):

            button_key = (
                f"{key_prefix}"
                f"_row_{row_index}"
                f"_key_{column_index}"
            )

            with columns[column_index]:

                if st.button(
                    character,
                    key=button_key,
                    use_container_width=True,
                ):

                    append_virtual_character(
                        value_key=value_key,
                        character=character,
                    )

                    st.rerun()

    # -----------------------------------------------------
    # CONTROL ROW
    # -----------------------------------------------------

    control_columns = st.columns(
        [2, 3, 2],
        gap="small",
    )

    with control_columns[0]:

        if st.button(
            "⌫ Backspace",
            key=f"{key_prefix}_backspace",
            use_container_width=True,
        ):

            remove_last_character(
                value_key=value_key,
            )

            st.rerun()

    with control_columns[1]:

        if st.button(
            "Space",
            key=f"{key_prefix}_space",
            use_container_width=True,
        ):

            add_space(
                value_key=value_key,
            )

            st.rerun()

    with control_columns[2]:

        if st.button(
            "🗑 Clear",
            key=f"{key_prefix}_clear",
            use_container_width=True,
        ):

            clear_virtual_input(
                value_key=value_key,
            )

            st.rerun()

    return str(
        st.session_state.get(
            value_key,
            "",
        )
    )


# =========================================================
# COLLAPSIBLE KEYBOARD
# =========================================================

def render_collapsible_virtual_keyboard(
    value_key: str,
    language: str = "English",
    key_prefix: Optional[str] = None,
    expanded: bool = False,
) -> str:
    """
    Render the virtual keyboard inside a Streamlit expander.

    Recommended for diagnosis forms and chat interfaces.
    """

    normalized_language = normalize_keyboard_language(
        language
    )

    label = (
        "⌨️ Open Virtual Keyboard"
        if normalized_language == "English"
        else "⌨️ वर्चुअल कीबोर्ड खोलें"
    )

    if key_prefix is None:

        key_prefix = (
            f"keyboard_expander_{value_key}"
        )

    with st.expander(
        label,
        expanded=expanded,
    ):

        return render_virtual_keyboard(
            value_key=value_key,
            language=language,
            key_prefix=key_prefix,
            show_title=False,
            compact=True,
        )


# =========================================================
# TEXT AREA WITH VIRTUAL KEYBOARD
# =========================================================

def render_multilingual_text_area(
    label: str,
    value_key: str,
    language: str = "English",
    placeholder: str = "",
    height: int = 120,
    help_text: Optional[str] = None,
    show_keyboard: bool = True,
    disabled: bool = False,
) -> str:
    """
    Render a Streamlit text area connected to the multilingual
    virtual keyboard.

    This is the recommended helper for diagnosis observations,
    farmer notes, symptom descriptions, and chat messages.

    IMPORTANT:
    The Streamlit widget and virtual keyboard share the same
    session-state key.
    """

    initialize_virtual_keyboard_state(
        value_key=value_key,
    )

    st.text_area(
        label=label,
        key=value_key,
        placeholder=placeholder,
        height=height,
        help=help_text,
        disabled=disabled,
    )

    if show_keyboard and not disabled:

        render_collapsible_virtual_keyboard(
            value_key=value_key,
            language=language,
            key_prefix=(
                f"keyboard_{value_key}"
            ),
        )

    return str(
        st.session_state.get(
            value_key,
            "",
        )
    )


# =========================================================
# TEXT INPUT WITH VIRTUAL KEYBOARD
# =========================================================

def render_multilingual_text_input(
    label: str,
    value_key: str,
    language: str = "English",
    placeholder: str = "",
    help_text: Optional[str] = None,
    show_keyboard: bool = True,
    disabled: bool = False,
) -> str:
    """
    Render a single-line text input connected to the
    multilingual virtual keyboard.
    """

    initialize_virtual_keyboard_state(
        value_key=value_key,
    )

    st.text_input(
        label=label,
        key=value_key,
        placeholder=placeholder,
        help=help_text,
        disabled=disabled,
    )

    if show_keyboard and not disabled:

        render_collapsible_virtual_keyboard(
            value_key=value_key,
            language=language,
            key_prefix=(
                f"keyboard_{value_key}"
            ),
        )

    return str(
        st.session_state.get(
            value_key,
            "",
        )
    )