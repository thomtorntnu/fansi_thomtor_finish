"""Offline Plotly HTML with axis-label controls for both 2D and 3D plots."""

from pathlib import Path


LABEL_EDITOR_SCRIPT = r"""
function installPlotLabelEditor(gd) {
    if (!gd || gd.dataset.axisEditorReady) return;
    gd.dataset.axisEditorReady = 'true';

    // Clean up curve labels in plots exported by older script versions.
    const names = gd.data.map(trace => (trace.name || '').replace(/\s+index\s+(?=\d+$)/i, ' '));
    if (names.some((name, i) => name !== (gd.data[i].name || ''))) {
        Plotly.restyle(gd, {name: names});
    }

    const scene = gd.layout.scene;
    const axes = scene ? ['x', 'y', 'z'] : ['x', 'y'];
    const form = document.createElement('form');
    form.setAttribute('aria-label', 'Edit plot axis labels');
    Object.assign(form.style, {
        display: 'flex', flexWrap: 'wrap', gap: '12px', alignItems: 'end',
        padding: '12px 18px', background: '#f3f5f7', font: '14px sans-serif'
    });
    const fields = [];
    axes.forEach(axis => {
        const key = (scene ? 'scene.' : '') + axis + 'axis.title.text';
        const settings = (scene || gd.layout)[axis + 'axis'] || {};
        const title = settings.title || {};
        const label = document.createElement('label');
        label.textContent = axis.toUpperCase() + ' axis name ';
        const input = document.createElement('input');
        input.type = 'text';
        input.value = typeof title === 'string' ? title : (title.text || '');
        Object.assign(input.style, {display: 'block', padding: '7px', width: '190px'});
        label.appendChild(input);
        form.appendChild(label);
        fields.push({key, input});
    });
    const button = document.createElement('button');
    button.type = 'submit';
    button.textContent = 'Apply labels';
    Object.assign(button.style, {padding: '8px 16px', cursor: 'pointer'});
    form.appendChild(button);
    form.addEventListener('submit', event => {
        event.preventDefault();
        const changes = {};
        fields.forEach(({key, input}) => { changes[key] = input.value; });
        Plotly.relayout(gd, changes);
    });
    gd.parentNode.insertBefore(form, gd);
    gd.style.height = 'calc(100vh - 140px)';
    gd.style.minHeight = '360px';
    Plotly.Plots.resize(gd);
}
"""


def write_interactive_html(figure, path):
    """Embed Plotly and an editor; labels change in the current browser view."""
    figure.write_html(
        str(path), include_plotlyjs=True, full_html=True, auto_open=False,
        default_height="95vh",
        config={"responsive": True, "scrollZoom": True, "displaylogo": False,
                "edits": {"axisTitleText": True}},
        post_script=LABEL_EDITOR_SCRIPT + "\ninstallPlotLabelEditor(document.getElementById('{plot_id}'));",
    )


def upgrade_existing_html(path):
    """Add the same controls to an already-exported Plotly HTML file in place."""
    path = Path(path)
    html = path.read_text(encoding="utf-8")
    if 'function installPlotLabelEditor(gd)' in html:
        updated = html.replace(
            r".replace(/^Scenario index (\d+)$/i, 'Scenario $1')",
            r".replace(/\s+index\s+(?=\d+$)/i, ' ')",
        )
        if updated == html:
            return False
        path.write_text(updated, encoding="utf-8")
        return True
    if 'Plotly.newPlot(' not in html or '</body>' not in html:
        raise ValueError(f"Not a recognized Plotly HTML export: {path}")
    # Existing exports may still be rendering when this script first executes.
    bootstrap = r"""
(function waitForPlot(attempt) {
    const gd = document.querySelector('.plotly-graph-div');
    if (gd && gd._fullLayout) installPlotLabelEditor(gd);
    else if (attempt < 200) setTimeout(() => waitForPlot(attempt + 1), 100);
})(0);
"""
    html = html.replace('</body>', '<script>\n' + LABEL_EDITOR_SCRIPT + bootstrap + '\n</script>\n</body>', 1)
    path.write_text(html, encoding="utf-8")
    return True
