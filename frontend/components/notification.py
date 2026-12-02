"""
=========================================================
Aloo Sahayak 2.0
Notification Component
=========================================================

Reusable notification component.

Author : Sudeshna Pan
=========================================================
"""

import streamlit as st


# ==========================================================
# Default Notifications
# ==========================================================

DEFAULT_NOTIFICATIONS = [

    {
        "title": "Welcome to Aloo Sahayak",
        "message": "Your AI farming assistant is ready.",
        "type": "success"
    },

    {
        "title": "Tip of the Day",
        "message": "Upload a clear potato image for better diagnosis.",
        "type": "info"
    }

]


# ==========================================================
# Initialize Notification Session
# ==========================================================

def initialize_notifications():

    if "notifications" not in st.session_state:

        st.session_state["notifications"] = DEFAULT_NOTIFICATIONS.copy()


# ==========================================================
# Add Notification
# ==========================================================

def add_notification(title, message, notification_type="info"):

    initialize_notifications()

    st.session_state["notifications"].insert(
        0,
        {
            "title": title,
            "message": message,
            "type": notification_type
        }
    )


# ==========================================================
# Get Notification Count
# ==========================================================

def get_notification_count():

    initialize_notifications()

    return len(st.session_state["notifications"])


# ==========================================================
# Clear Notifications
# ==========================================================

def clear_notifications():

    st.session_state["notifications"] = []


# ==========================================================
# Render Notification Panel
# ==========================================================

def render_notifications():

    initialize_notifications()

    count = get_notification_count()

    with st.popover(f"🔔 {count}"):

        st.subheader("Notifications")

        if count == 0:

            st.info("No new notifications.")

            return

        for notification in st.session_state["notifications"]:

            if notification["type"] == "success":

                st.success(
                    f"**{notification['title']}**\n\n"
                    f"{notification['message']}"
                )

            elif notification["type"] == "warning":

                st.warning(
                    f"**{notification['title']}**\n\n"
                    f"{notification['message']}"
                )

            elif notification["type"] == "error":

                st.error(
                    f"**{notification['title']}**\n\n"
                    f"{notification['message']}"
                )

            else:

                st.info(
                    f"**{notification['title']}**\n\n"
                    f"{notification['message']}"
                )

        st.divider()

        if st.button(
            "Clear Notifications",
            use_container_width=True
        ):

            clear_notifications()

            st.rerun()