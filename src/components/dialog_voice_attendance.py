
import streamlit as st
from src.pipelines.voice_pipeline import process_bulk_audio
from src.database.config import supabase
import pandas as pd

from src.components.dialog_attendance_results import show_attendance_result
from datetime import datetime


@st.dialog('Voice Attendance')
def voice_attendance_dialog(selected_subject_id):

    st.write(
        'Record audio of students saying I am present. '
        'Then AI will recognize the students.'
    )

    # Record classroom audio
    audio_data = st.audio_input("Record classroom audio")

    if st.button(
        'Analyze Audio',
        width='stretch',
        type='primary'
    ):

        # 1. Check whether audio is recorded
        if audio_data is None:
            st.warning("Please record classroom audio before analyzing.")
            return

        # 2. Get audio bytes
        audio_bytes = audio_data.getvalue()

        if not audio_bytes:
            st.error("The recorded audio is empty. Please record again.")
            return

        with st.spinner('Processing audio data...'):

            # 3. Fetch enrolled students
            enrolled_res = (
                supabase.table('subject_students')
                .select("*, students(*)")
                .eq('subject_id', selected_subject_id)
                .execute()
            )

            enrolled_students = enrolled_res.data

            if not enrolled_students:
                st.warning('No students enrolled in this course.')
                return

            # 4. Create candidate voice embeddings
            candidates_dict = {
                s['students']['student_id']:
                s['students']['voice_embedding']
                for s in enrolled_students
                if s.get('students')
                and s['students'].get('voice_embedding')
            }

            if not candidates_dict:
                st.error(
                    'No enrolled students have registered voice profiles.'
                )
                return

            # 5. Process classroom audio
            detected_scores = process_bulk_audio(
                audio_bytes,
                candidates_dict
            )

            results = []
            attendance_to_log = []

            current_timestamp = datetime.now().strftime(
                "%Y-%m-%dT%H:%M:%S"
            )

            # 6. Generate attendance results
            for node in enrolled_students:

                student = node['students']

                score = detected_scores.get(
                    student['student_id'], 0.0
                )

                is_present = bool(score > 0)

                results.append({
                    "Name": student['name'],
                    "ID": student['student_id'],
                    "Source": score if is_present else "-",
                    "Status": "✅ Present" if is_present else "❌ Absent"
                })

                attendance_to_log.append({
                    'student_id': student['student_id'],
                    'subject_id': selected_subject_id,
                    'timestamp': current_timestamp,
                    'is_present': is_present
                })

            # 7. Save results in session state
            st.session_state.voice_attendance_results = (
                pd.DataFrame(results),
                attendance_to_log
            )

    # 8. Display attendance results
    if st.session_state.get('voice_attendance_results'):

        st.divider()

        df_results, logs = st.session_state.voice_attendance_results

        show_attendance_result(df_results, logs)
