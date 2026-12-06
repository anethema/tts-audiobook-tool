"""Visual tokens and layout for the audiobook studio."""

from __future__ import annotations

import gradio as gr


def studio_theme() -> gr.themes.Soft:
    return gr.themes.Soft(
        primary_hue="teal",
        secondary_hue="teal",
        neutral_hue="slate",
        font=["Segoe UI", "system-ui", "sans-serif"],
        font_mono=["ui-monospace", "Consolas", "monospace"],
    ).set(
        body_background_fill="#f0f4f3",
        body_background_fill_dark="#111a1c",
        body_text_color="#182c2e",
        body_text_color_dark="#e7f3ef",
        body_text_color_subdued="#4e6667",
        body_text_color_subdued_dark="#afc6c2",
        background_fill_primary="#ffffff",
        background_fill_primary_dark="#192629",
        background_fill_secondary="#f1f6f5",
        background_fill_secondary_dark="#222f32",
        border_color_primary="#cedbd8",
        border_color_primary_dark="#3a4e50",
        block_background_fill="*background_fill_primary",
        block_background_fill_dark="*background_fill_primary",
        block_label_background_fill="transparent",
        block_label_background_fill_dark="transparent",
        block_label_border_width="0px",
        block_label_border_width_dark="0px",
        block_label_padding="0px",
        block_label_text_color="*body_text_color",
        block_label_text_color_dark="*body_text_color",
        block_label_text_weight="600",
        block_title_text_color="*body_text_color",
        block_title_text_color_dark="*body_text_color",
        block_title_text_weight="600",
        checkbox_label_background_fill_selected="#e4f3ee",
        checkbox_label_background_fill_selected_dark="#264341",
        checkbox_label_text_color_selected="#00574f",
        checkbox_label_text_color_selected_dark="#c8f8ed",
        input_background_fill="*background_fill_secondary",
        input_background_fill_dark="*background_fill_secondary",
        button_primary_background_fill="#00685f",
        button_primary_background_fill_hover="#00554e",
        button_primary_background_fill_dark="#78dfcc",
        button_primary_background_fill_hover_dark="#9aebdb",
        button_primary_text_color="#ffffff",
        button_primary_text_color_dark="#102c29",
        button_secondary_background_fill="#e7f0ed",
        button_secondary_background_fill_hover="#dbeae5",
        button_secondary_background_fill_dark="#29413f",
        button_secondary_background_fill_hover_dark="#34514e",
        button_secondary_text_color="#234643",
        button_secondary_text_color_dark="#ddf5ef",
    )


STUDIO_CSS = """
.gradio-container {
    --studio-accent-text: #00645c;
    --studio-accent-surface: #e7f3ef;
    --studio-shadow: 0 2px 5px #153d3910;
    box-sizing: border-box;
    width: 100% !important;
    max-width: 1440px !important;
    margin-inline: auto;
    padding: 24px clamp(12px, 3vw, 40px) !important;
}
.gradio-container > .main { padding: 0; }
.dark .gradio-container, .gradio-container.dark {
    --studio-accent-text: #8ce5d3;
    --studio-accent-surface: #264341;
    --studio-shadow: 0 2px 5px #0003;
}
#studio-header {
    display: grid;
    grid-template-columns: 42px minmax(0, 1fr);
    align-items: center;
    gap: 12px;
    margin: 0;
    padding: 0 0 12px;
    border-bottom: 1px solid var(--border-color-primary);
}
#studio-brand-mark { flex: 0 0 42px; width: 42px; padding: 0; overflow: visible; }
#studio-brand-mark .html-container { padding: 0; overflow: visible; }
#app-heading, #app-heading .prose { overflow: visible; }
.studio-mark {
    display: flex;
    width: 42px;
    height: 42px;
    align-items: center;
    justify-content: center;
    gap: 3px;
    border-radius: 12px;
    background: var(--studio-accent-surface);
    color: var(--studio-accent-text);
}
.studio-mark i { width: 3px; height: 9px; border-radius: 2px; background: currentColor; }
.studio-mark i:nth-child(even) { height: 15px; }
.studio-mark i:nth-child(3) { height: 23px; }
#app-heading h1, .studio-card-heading h2 { margin: 0; color: var(--body-text-color); }
#app-heading h1 { font-size: clamp(1.38rem, 2.6vw, 1.9rem); letter-spacing: -0.045em; }
.studio-card-heading h2 { font-size: 1.12rem; font-weight: 700; letter-spacing: -0.025em; }
#studio-workspace { display: grid; grid-template-columns: minmax(255px, 1fr) minmax(0, 3.3fr); gap: 16px; }
#studio-workspace > * { min-width: 0 !important; }
#studio-workspace:has([aria-controls="series-builder-tab"][aria-selected="true"]) {
    grid-template-columns: minmax(0, 1fr);
}
#studio-workspace:has([aria-controls="series-builder-tab"][aria-selected="true"]) > #voice-settings { display: none; }
#series-builder-tab { width: 100%; max-width: 1060px; margin-inline: auto; }
#studio-tabs > .tab-wrapper { border: 0; padding-bottom: 0; }
#studio-tabs > .tab-wrapper > [role="tablist"] {
    display: flex;
    flex-wrap: wrap;
    gap: 4px;
    min-height: 40px;
    margin: 0;
    padding: 4px;
    border: 1px solid var(--border-color-primary);
    border-radius: 12px;
    background: var(--background-fill-primary);
}
#studio-tabs > .tab-wrapper button[role="tab"] {
    border: 0;
    border-radius: 8px;
    color: var(--body-text-color-subdued);
    padding: 9px 12px;
    font-weight: 650;
}
#studio-tabs > .tab-wrapper button[aria-selected="true"] {
    background: var(--studio-accent-surface);
    color: var(--studio-accent-text);
}
#studio-tabs > .tabitem { border: none; padding: 0; }
.studio-card {
    box-sizing: border-box;
    gap: 8px;
    padding: 16px;
    border: 1px solid var(--border-color-primary);
    border-radius: 14px;
    background: var(--background-fill-primary);
    box-shadow: var(--studio-shadow);
}
.studio-book-sources, .studio-production { gap: 12px; }
.studio-book-sources > .column { gap: 8px; }
.studio-projects {
    padding-inline-start: 16px;
    border-inline-start: 1px solid var(--border-color-primary);
}
.studio-import-file {
    border-style: dashed;
    background: var(--background-fill-secondary);
}
.studio-import-file button > .wrap, #narrator-reference button > .wrap {
    height: auto !important;
    min-height: 0;
    line-height: 1.25;
}
.studio-import-file .icon-wrap { height: 16px; }
.studio-import-file .icon-wrap svg { height: 16px; width: 16px; }
#narrator-reference button { min-height: 126px; }
#llm-key-status p {
    margin: 0;
    color: var(--body-text-color-subdued);
    font-size: 0.84rem;
}
#voice-settings .voice-reference-description p {
    margin: 0;
    color: var(--body-text-color-subdued);
    font-size: 0.85rem;
}
#sample-players > div { flex: 1 1 275px; }
#line-voice-picker > .wrap:has(> label) {
    display: grid;
    grid-template-columns: minmax(0, 1fr);
    max-height: 25rem;
    overflow-y: auto;
}
#line-voice-picker label { align-items: baseline; overflow-wrap: anywhere; }
@media (max-width: 925px) {
    .studio-book-sources { flex-direction: column; }
    .studio-book-sources > * { min-width: 0 !important; width: 100%; }
    .studio-projects { padding: 12px 0 0; border-inline-start: 0; border-top: 1px solid var(--border-color-primary); }
}
@media (max-width: 760px) {
    #studio-workspace { grid-template-columns: minmax(0, 1fr); }
    #studio-main { grid-row: 1; }
    #voice-settings { grid-row: 2; }
    .studio-production > * { min-width: min(100%, 260px) !important; }
    .studio-import-file .icon-wrap { display: none; }
}
"""
