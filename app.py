import shutil
import subprocess
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
PROPORTION_FILE = APP_DIR / "monocyte_subtype_proportions.csv"
EXPRESSION_FILE = APP_DIR / "patient_gene_expression.csv.gz"
EXPRESSION_GROUPS_FILE = APP_DIR / "patient_expression_groups.csv"
CLINICAL_FILE = APP_DIR / "patient_filter_metadata.csv"
BARCODE_FILE = APP_DIR / "patient_cell_barcodes.csv.gz"
SEURAT_FILE = APP_DIR / "GSE220969_seurat_object.rds"
CELL_LOOKUP_SCRIPT = APP_DIR / "lookup_cell_expression.R"
SERUM_FILE = APP_DIR / "serum_cytokine_concentrations.csv"

DISEASE_LABELS = {
    "Healthy": "Healthy controls",
    "dengue": "Dengue",
    "DWS": "Dengue with warning signs",
    "S_dengue": "Severe dengue progressors",
}

SUBTYPE_LABELS = {
    "classical monocytes": "Classical monocytes",
    "intermediate monocytes": "Intermediate monocytes",
    "non-classical monocytes": "Non-classical monocytes",
}

DISEASE_ORDER = list(DISEASE_LABELS.values())
DISEASE_AXIS_LABELS = ("Healthy", "Dengue", "Warning signs", "Severe progressors")
DISEASE_COLORS = ("#208447", "#586982", "#A85D0A", "#B42332")
BOX_CAPTION = "Boxes show the middle 50% of patient values; the line inside is the median."


def read_patient_data(path):
    data = pd.read_csv(path, dtype={"ID": str})
    data["disease_group"] = data["condition"].replace(DISEASE_LABELS)
    return data


@st.cache_data
def read_expression_data(expression_modified, groups_modified):
    expression = pd.read_csv(EXPRESSION_FILE, index_col="gene")
    groups = read_patient_data(EXPRESSION_GROUPS_FILE)
    return expression, groups


@st.cache_data
def read_clinical_data(groups_modified, clinical_modified):
    group_fields = ["ID", "disease_group", "sex", "infection"]
    patients = read_patient_data(EXPRESSION_GROUPS_FILE)[group_fields].drop_duplicates()
    clinical = pd.read_csv(CLINICAL_FILE, dtype={"ID": str})
    patients = patients.merge(clinical, on="ID", how="left", validate="one_to_one")
    patients["age_filter"] = patients["age"].astype("Int64").astype("string").fillna("Unknown")
    patients["day_filter"] = patients["fever_day"].astype("Int64").astype("string").fillna("Unknown")
    return patients


def numeric_filter_options(series):
    return sorted(series.unique(), key=lambda value: (value == "Unknown", int(value) if value != "Unknown" else 0))


def select_patients(patients):
    selected = patients
    with st.sidebar:
        st.header("Patient filters")
        filters = {
            "ID": st.multiselect("Patient / Sample ID", sorted(patients["ID"].unique())),
            "disease_group": st.multiselect("Diagnosis", DISEASE_ORDER),
            "age_filter": st.multiselect("Age (years)", numeric_filter_options(patients["age_filter"])),
            "sex": st.multiselect("Sex", sorted(patients["sex"].dropna().unique())),
            "infection": st.multiselect("Infection history", sorted(patients["infection"].dropna().unique())),
            "day_filter": st.multiselect(
                "Fever day at collection", numeric_filter_options(patients["day_filter"]),
                help="Day of fever as recorded in Supplementary Table 1. Unknown values are kept as Unknown.",
            ),
        }
        for column, values in filters.items():
            if values:
                selected = selected.loc[selected[column].isin(values)]
        st.caption(f"Patient samples matching filters: {len(selected)} / {len(patients)}")
    return selected


@st.cache_data
def read_barcodes(modified):
    return pd.read_csv(BARCODE_FILE, dtype={"ID": str}).fillna(
        {"cell_type": "Unannotated", "cell_subtype": "Unannotated"}
    )


@st.cache_data(max_entries=128)
def cell_expression(barcode, gene, data_modified, script_modified):
    program = shutil.which("Rscript")
    paths = [str(CELL_LOOKUP_SCRIPT), str(SEURAT_FILE)]
    if not program:
        for directory in (Path("C:/Program Files/R"), Path("/mnt/c/Program Files/R")):
            programs = list(directory.glob("R-*/bin/Rscript.exe"))
            if not programs:
                continue
            program = str(max(programs, key=lambda p: tuple(map(int, p.parents[1].name[2:].split(".")))))
            if directory.is_absolute() and directory.as_posix().startswith("/mnt/"):
                paths = [
                    subprocess.check_output(["wslpath", "-w", path], text=True).strip()
                    for path in paths
                ]
            break
    if not program:
        raise FileNotFoundError("Cell lookup requires Rscript and the R Matrix package.")
    result = subprocess.run(
        [program, "--vanilla", *paths, barcode, gene],
        check=True, capture_output=True, text=True, timeout=45,
    )
    raw, total, cp10k, logged = result.stdout.strip().split("\t")
    return float(raw), float(total), float(cp10k), float(logged)


def add_distribution_box(figure, position, values):
    figure.add_box(
        x=[position] * len(values),
        y=values,
        width=0.44,
        quartilemethod="linear",
        boxpoints=False,
        fillcolor="rgba(126, 143, 162, 0.15)",
        line={"color": "#536579", "width": 1.5},
        whiskerwidth=0.55,
        hoverinfo="skip",
        showlegend=False,
    )


def draw_patient_chart(
    patient_data, summary, title, value_column, y_label, disease_groups,
    value_format="%{y:.3f}",
):
    figure = go.Figure()
    group_labels = []
    show_cell_count = "cell_count" in patient_data.columns
    hover_fields = ["ID", "cell_count"] if show_cell_count else ["ID"]
    hover = "Sample: %{customdata[0]}<br>"
    if show_cell_count:
        hover += "Cell count: %{customdata[1]} cells<br>"
    hover += f"{y_label}: {value_format}<extra>%{{fullData.name}}</extra>"

    for position, label in enumerate(disease_groups):
        label_index = DISEASE_ORDER.index(label)
        axis_label = DISEASE_AXIS_LABELS[label_index]
        color = DISEASE_COLORS[label_index]
        patients = patient_data.loc[patient_data["disease_group"] == label].sort_values("ID")
        count = len(patients)
        group_labels.append(f"{axis_label}<br>n={count}")
        if not count:
            continue

        values = patients[value_column]
        add_distribution_box(figure, position, values)
        offsets = [
            (index - (count - 1) / 2) * 0.36 / max(count - 1, 1)
            for index in range(count)
        ]
        figure.add_scatter(
            x=[position + offset for offset in offsets],
            y=patients[value_column],
            mode="markers",
            name=label,
            marker={"color": color, "size": 12, "line": {"color": "white", "width": 1}},
            customdata=patients[hover_fields],
            hovertemplate=hover,
            showlegend=False,
        )
        if summary == "Mean":
            center = float(values.mean())
            figure.add_scatter(
                x=[position - 0.27, position + 0.27],
                y=[center, center],
                mode="lines",
                name="Group mean",
                line={"color": "#18202B", "width": 2, "dash": "dash"},
                hovertemplate=f"{value_format}<extra>%{{fullData.name}}</extra>",
                showlegend=False,
            )

    figure.update_layout(
        title=title,
        template="plotly_white",
        height=470,
        margin={"l": 40, "r": 20, "t": 56, "b": 85},
        hovermode="closest",
    )
    figure.update_xaxes(
        tickvals=list(range(len(disease_groups))),
        ticktext=group_labels,
        range=[-0.5, len(disease_groups) - 0.5],
        showgrid=False,
    )
    figure.update_yaxes(title_text=y_label, rangemode="tozero")
    st.plotly_chart(figure)


st.set_page_config(page_title="Dengue scRNA-seq Explorer")
st.title("Dengue scRNA-seq Explorer")

expression_tab, proportions_tab, serum_tab, cells_tab = st.tabs(
    ["Gene Expression", "Cell Proportions", "Serum Cytokines", "Cell Lookup"]
)

if not CLINICAL_FILE.is_file() or not EXPRESSION_GROUPS_FILE.is_file():
    st.error(f"Place {CLINICAL_FILE.name} and {EXPRESSION_GROUPS_FILE.name} next to app.py.")
    st.stop()

patient_metadata = read_clinical_data(
    EXPRESSION_GROUPS_FILE.stat().st_mtime_ns, CLINICAL_FILE.stat().st_mtime_ns
)
matching_patients = select_patients(patient_metadata)

with proportions_tab:
    st.subheader("Monocyte Subtype Proportions")

    if not PROPORTION_FILE.is_file():
        st.info(f"Place {PROPORTION_FILE.name} in the same folder as app.py.")
    else:
        proportions = read_patient_data(PROPORTION_FILE)

        selected_subtype = st.selectbox(
            "Monocyte subtype",
            options=list(SUBTYPE_LABELS),
            format_func=SUBTYPE_LABELS.__getitem__,
        )
        selected_data = proportions.loc[
            proportions["cell_subtype"].eq(selected_subtype)
            & proportions["ID"].isin(matching_patients["ID"])
        ]
        plot_data = selected_data.dropna(subset=["percent"])

        if plot_data.empty:
            st.info("No samples have an available proportion for this subtype.")
        else:
            proportion_figure = px.strip(
                plot_data,
                x="disease_group",
                y="percent",
                hover_data={
                    "ID": True, "percent": ":.1f", "subtype_count": True, "total_monocytes": True
                },
                category_orders={"disease_group": DISEASE_ORDER},
                labels={
                    "disease_group": "Disease group",
                    "percent": (
                        f"{SUBTYPE_LABELS[selected_subtype]} "
                        "(% of all monocytes)"
                    ),
                    "ID": "Sample ID",
                    "subtype_count": "Subtype count (cells)",
                    "total_monocytes": "Total monocyte count (cells)",
                },
            )
            dot_traces = proportion_figure.data
            for label in DISEASE_ORDER:
                group = plot_data.loc[plot_data["disease_group"] == label]
                if not group.empty:
                    add_distribution_box(proportion_figure, label, group["percent"])
            proportion_figure.data = proportion_figure.data[len(dot_traces):] + dot_traces
            proportion_figure.update_layout(boxmode="overlay")
            proportion_figure.update_yaxes(range=[0, 100], ticksuffix="%")
            st.plotly_chart(proportion_figure)

            missing_count = len(selected_data) - len(plot_data)
            st.caption(
                f"Each point represents one patient sample. "
                f"Proportions are available for {len(plot_data)} of "
                f"{len(selected_data)} samples. "
                f"Samples without available monocytes: {missing_count}."
            )
            st.caption(
                "Proportion (%) = subtype cell count / total monocyte cell count × 100. "
                f"{BOX_CAPTION}"
            )

with expression_tab:
    if not EXPRESSION_FILE.is_file() or not EXPRESSION_GROUPS_FILE.is_file():
        st.info(f"Place {EXPRESSION_FILE.name} and {EXPRESSION_GROUPS_FILE.name} next to app.py.")
    else:
        expression, sample_groups = read_expression_data(
            EXPRESSION_FILE.stat().st_mtime_ns, EXPRESSION_GROUPS_FILE.stat().st_mtime_ns
        )
        genes = sorted(expression.index.tolist())
        cell_types = sorted(sample_groups["cell_type"].unique())
        gene_column, cell_column = st.columns(2)
        gene = gene_column.selectbox("Gene", genes, index=genes.index("ISG15"))
        cell_type = cell_column.selectbox(
            "Cell type", cell_types, index=cell_types.index("Monocytes")
        )
        with st.expander("Expression range"):
            lower, upper = st.columns(2)
            minimum = lower.number_input("Minimum mean log1p(CP10K)", min_value=0.0, value=None)
            maximum = upper.number_input("Maximum mean log1p(CP10K)", min_value=0.0, value=None)
            st.caption("Leave either limit blank to keep that side of the range open.")
        summary = st.segmented_control(
            "Group summary", ["Mean", "Median"], default="Mean",
            required=True, label_visibility="collapsed"
        )

        plot_data = sample_groups.loc[
            sample_groups["cell_type"].eq(cell_type)
            & sample_groups["ID"].isin(matching_patients["ID"])
        ].copy()
        plot_data["expression"] = plot_data["expression_key"].map(expression.loc[gene])
        plot_data = plot_data.dropna(subset=["expression"])

        if minimum is not None:
            plot_data = plot_data.loc[plot_data["expression"] >= minimum]
        if maximum is not None:
            plot_data = plot_data.loc[plot_data["expression"] <= maximum]

        if minimum is not None and maximum is not None and minimum > maximum:
            st.warning("Minimum expression must be no greater than maximum expression.")
        elif plot_data.empty:
            st.info("No patient samples match these filters.")
        else:
            draw_patient_chart(
                plot_data, summary, f"{gene} expression in {cell_type}", "expression",
                "Mean expression [log1p(CP10K)]", DISEASE_ORDER,
            )
            mean_caption = " Dashed lines mark group means." if summary == "Mean" else ""
            st.caption(
                "CP10K is the gene count per 10,000 total counts in each cell. "
                "Each dot averages ln(1 + CP10K) across the selected cells in one patient sample. "
                f"{BOX_CAPTION}{mean_caption} Group counts reflect the current filters."
            )

with serum_tab:
    st.subheader("Serum Cytokine Concentrations")
    if not SERUM_FILE.is_file():
        st.info(f"Place {SERUM_FILE.name} next to app.py.")
    else:
        serum = read_patient_data(SERUM_FILE)
        markers = sorted(serum.columns.difference(["ID", "condition", "disease_group"]))
        marker = st.selectbox("Cytokine or protein", markers, index=markers.index("IL-15"))
        serum_summary = st.segmented_control(
            "Serum group summary", ["Mean", "Median"], default="Median",
            required=True, label_visibility="collapsed",
        )
        serum_groups = [label for label in DISEASE_ORDER if label in serum["disease_group"].values]
        available = serum.loc[serum["ID"].isin(matching_patients["ID"])]
        measured = available.dropna(subset=[marker])
        if measured.empty:
            st.info("No serum concentration measurements match the current filters.")
        else:
            draw_patient_chart(
                measured, serum_summary, f"Serum {marker}", marker,
                "Serum concentration (pg/mL)", serum_groups, value_format="%{y:.2f} pg/mL",
            )
            mean_caption = " Dashed lines mark group means." if serum_summary == "Mean" else ""
            st.caption(
                f"{len(measured)} of {len(available)} matching serum samples have a recorded "
                f"{marker} concentration. Each dot represents one patient sample. "
                f"{BOX_CAPTION}{mean_caption}"
            )
        st.caption(
            "Source: Supplementary Table 6. This workbook contains serum values for "
            "8 dengue samples and 7 severe dengue progressor samples. "
            "Zeros are shown as recorded."
        )

with cells_tab:
    st.subheader("Single-cell expression")
    if not EXPRESSION_FILE.is_file() or not BARCODE_FILE.is_file():
        st.info("Cell lookup requires the expression gene list and barcode index.")
    else:
        expression, _ = read_expression_data(
            EXPRESSION_FILE.stat().st_mtime_ns, EXPRESSION_GROUPS_FILE.stat().st_mtime_ns
        )
        cells = read_barcodes(BARCODE_FILE.stat().st_mtime_ns)
        cells = cells.loc[cells["ID"].isin(matching_patients["ID"])]
        cell_type_selection = st.selectbox(
            "Cell type", ["All", *sorted(cells["cell_type"].unique())], key="lookup_type"
        )
        if cell_type_selection != "All":
            cells = cells.loc[cells["cell_type"].eq(cell_type_selection)]
        cell_gene = st.selectbox("Gene", sorted(expression.index), key="lookup_gene")
        barcode = st.text_input("Cell barcode", placeholder="Paste the full barcode from the dataset").strip()
        if cells.empty:
            st.info("No cells match the current filters.")
        elif not barcode:
            st.caption(f"Example barcode from the current selection: {cells.iloc[0]['barcode']}")
        else:
            cell = cells.loc[cells["barcode"].eq(barcode)]
            if cell.empty:
                st.info("This barcode was not found among cells matching the current filters.")
            else:
                cell = cell.iloc[0]
                st.caption(f"Sample {cell['ID']} · {cell['cell_type']} · {cell['cell_subtype']}")
                if not CELL_LOOKUP_SCRIPT.is_file() or not SEURAT_FILE.is_file():
                    st.info("Single-cell expression requires the local Seurat file and lookup script.")
                else:
                    try:
                        raw, total, normalized, logged = cell_expression(
                            barcode, cell_gene, SEURAT_FILE.stat().st_mtime_ns,
                            CELL_LOOKUP_SCRIPT.stat().st_mtime_ns,
                        )
                    except FileNotFoundError as error:
                        st.info(str(error))
                    except (subprocess.SubprocessError, ValueError, OSError):
                        st.error("Cell expression could not be loaded. Check the local R installation and Seurat file.")
                    else:
                        fields = st.columns(4)
                        fields[0].metric("Stored gene count", f"{raw:.3f}")
                        fields[1].metric("Stored total count", f"{total:.3f}")
                        fields[2].metric("CP10K", f"{normalized:.3f}")
                        fields[3].metric("log1p(CP10K)", f"{logged:.3f}")
