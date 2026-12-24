                "Mobile Match", "Address Match Score", "House Match",
                "Query House", "Record House", "Query Sector", "Record Sector",
                "Final Match Score", "TinyBERT Raw Score",
            ]
            display_cols = [c for c in display_cols if c and c in final.columns]
            st.subheader("Ranked matches")
            st.dataframe(style_results(final[display_cols]), use_container_width=True, hide_index=True)
            st.caption(
                "Exact mobile matches are ranked first. Remaining rows are ranked by structured address similarity; "
                "TinyBERT is only a secondary address reranker. Scores are ranking aids, not probabilities."
            )


# ============================================================
# EXPORT
# ============================================================

if st.session_state.last_results is not None:
    st.divider()
    st.subheader("⬇️ Export results")
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        st.session_state.last_results.to_excel(writer, index=False, sheet_name="Matches")
        ws = writer.sheets["Matches"]
        red = PatternFill(fill_type="solid", fgColor="B71C1C")
        pale = PatternFill(fill_type="solid", fgColor="EF9A9A")
        white = Font(color="FFFFFF", bold=True)
        dark = Font(color="300000", bold=True)
        for row_num in range(2, min(4, ws.max_row) + 1):
            fill, font = (red, white) if row_num == 2 else (pale, dark)
            for cell in ws[row_num]:
                cell.fill = fill
                cell.font = font

    st.download_button(
        "Download matches (.xlsx)",
        data=output.getvalue(),
        file_name="address_match_results.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        use_container_width=True,
    )

st.divider()
st.caption("AI Address Match Tester · Google Sheets access is read-only.")
