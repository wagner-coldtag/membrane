"""
LAMMPS Gas Analysis — Streamlit app
====================================

PARSING ASSUMPTIONS (please sanity-check against your actual files):

1. Thermo data (equil.log / run.log)
   - These are RAW LAMMPS log files. A thermo table is detected as any line
     whose first token is exactly "Step", followed by numeric rows, until a
     non-numeric / wrong-width row is hit (e.g. "Loop time of ...").
   - All thermo blocks found in a single log file are concatenated in order,
     so multiple `run` commands inside one log file are handled.
   - run.log's Step counter is assumed to reset to (or continue from) 0, so it
     is offset by adding equil.log's max Step, giving one continuous timeline.
   - Duplicate Step values at the equil/run boundary are dropped (equil kept).

2. Density profiles (profile_equil.dat / profile_run.dat, or for mixtures
   <species>_profile_equil.dat / <species>_profile_run.dat)
   - Assumed to be `fix ave/chunk` output: comment lines start with "#", and
     the LAST comment line gives the column names (e.g.
     "# Chunk Coord1 Ncount density/mass").
   - Data is organized in blocks: a short header row
     "<timestep> <n_chunks> [<total_count>]" followed by n_chunks data rows.
   - The density profile is now tied to the Molar Flux Analysis section: only
     the blocks whose timestep falls inside the same fitting time-window used
     for the flux linear regression are averaged together (same window,
     same logic, applied to whichever dataset/species you're analyzing).
   - For mixtures, flux + density are computed separately per component
     (v_nz_<species> and <species>_profile_*.dat), not as a mixture total.
   - The mass-density column is auto-detected as any column name containing
     "density" (case-insensitive); otherwise the last column is used.

3. dC/dx (concentration gradient)
   - A separate position (x) window can be selected on the density profile,
     independent of the flux time window, and a linear regression is fit to
     the concentration profile in that x-range.

4. Unit conversion mass density -> molar concentration (mol/m^3)
   - Default assumption: LAMMPS "real" units, so the density column is in
     g/mol per Å^3 (the raw compute chunk/atom density/mass output, i.e. NOT
     yet divided by Avogadro's number):
         mol/m^3 = (density / molar_mass[g/mol]) * 1e30 / N_A
   - Alternative toggle: density already given as physical g/cm^3:
         mol/m^3 = density * 1e6 / molar_mass[g/mol]

5. Molar masses (g/mol): CO2 = 44.01, CH4 = 16.04, N2 = 28.01.
   Edit MOLAR_MASS below if you need different values.

If any of these assumptions don't match your actual file formats, the
parsing functions (parse_lammps_log, parse_chunk_profile) are the places to
adjust.
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.stats import linregress

# -----------------------------------
# Configuration
# -----------------------------------

CASES = {
    "CO₂": "co2",
    "CH₄": "ch4",
    "N₂": "n2",
    "CO₂ + N₂ (50/50)": "mixture_cn",
    "CO₂ + CH₄ (50/50)": "mixture_cc",
    "CO₂ + CH₄ (long)": "mix_cc_doubled",
    "CO₂ + CH₄ (two membranes)": "two_membranes",
    "CO₂ + CH₄ (refill system)": "refill_system",
    "CO₂ + CH₄ (refill feed)": "refill_feed",
    "CO₂(0.6nm)": "0.6nmCO2",
    "CH₄(0.6nm)": "0.6nmCH4",
    "CO₂ + CH₄ (0.9nm)": "shortest",
    "CO₂ + CH₄ (0.8nm)": "0.8nm",
    "CO₂ + CH₄ (0.7nm)": "0.7nm",
    "CO₂ + CH₄ (0.6nm)": "0.6nm",
    "CO₂ + CH₄ (0.5nm)": "0.5nm",



}

# Which pure-species prefixes make up each mixture folder, and what their
# profile files are named: <species>_profile_equil.dat / <species>_profile_run.dat
MIXTURE_COMPONENTS = {
    "mixture_cn": ["co2", "n2"],
    "mixture_cc": ["co2", "ch4"],
    "shortest": ["co2", "ch4"],
    "0.8nm": ["co2", "ch4"],
    "0.7nm": ["co2", "ch4"],
    "0.6nm": ["co2", "ch4"],
    "0.5nm": ["co2", "ch4"],
    "mix_cc_doubled": ["co2", "ch4"],
    "two_membranes": ["co2", "ch4"],
    "refill_system": ["co2", "ch4"],
    "refill_feed": ["co2", "ch4"],

}

SPECIES_LABEL = {"co2": "CO₂", "ch4": "CH₄", "n2": "N₂"}

MOLAR_MASS = {  # g/mol
    "co2": 44.01,
    "ch4": 16.04,
    "n2": 28.01,
}

# Two membrane sizes, each holding the same set of case subfolders
# (co2 / ch4 / n2 / mixture_cn / mixture_cc) under its own top-level folder.
MEMBRANE_FOLDER = {
    "0.6 nm": "membrane_06nm",
    "1 nm": "membrane_1nm",
    "2 nm": "membrane_2nm",

}
MEMBRANE_PORE_AREA_A2 = {  # Å², used as the default membrane area
    "0.6 nm": 252.0,
    "1 nm": 420.0,
    "2 nm": 840.0,
}

TIMESTEP_FS = 2.0
AVOGADRO = 6.02214076e23


# -----------------------------------
# LAMMPS log parsing
# -----------------------------------

@st.cache_data
def parse_lammps_log(path_str):
    """Extract and concatenate all thermo tables from a raw LAMMPS log file."""
    path = Path(path_str)
    if not path.exists():
        return None

    lines = path.read_text(errors="ignore").splitlines()
    blocks = []
    i, n = 0, len(lines)

    while i < n:
        tokens = lines[i].split()
        if tokens and tokens[0] == "Step":
            header = tokens
            data_rows = []
            j = i + 1
            while j < n:
                row_tokens = lines[j].split()
                if not row_tokens:
                    break
                if len(row_tokens) != len(header):
                    break
                try:
                    row_vals = [float(x) for x in row_tokens]
                except ValueError:
                    break
                data_rows.append(row_vals)
                j += 1
            if data_rows:
                blocks.append(pd.DataFrame(data_rows, columns=header))
            i = j
        else:
            i += 1

    if not blocks:
        return None

    return pd.concat(blocks, ignore_index=True)


@st.cache_data
def load_case_thermo(folder):
    """Load equil.log + run.log for a case, stitching Step into one continuous
    timeline. Returns (df, boundary_time_ns) or (None, None)."""
    folder = Path(folder)
    equil_path = folder / "equil.log"
    run_path = folder / "run.log"

    df_equil = parse_lammps_log(str(equil_path))
    df_run = parse_lammps_log(str(run_path))

    if df_equil is None and df_run is None:
        return None, None

    if df_equil is None:
        df_run = df_run.copy()
        df_run["phase"] = "run"
        df = df_run
        boundary_step = 0.0
    elif df_run is None:
        df_equil = df_equil.copy()
        df_equil["phase"] = "equil"
        df = df_equil
        boundary_step = float(df_equil["Step"].max())
    else:
        df_equil = df_equil.copy()
        df_run = df_run.copy()
        df_equil["phase"] = "equil"
        df_run["phase"] = "run"

        offset = df_equil["Step"].max()
        df_run["Step"] = df_run["Step"] + offset
        boundary_step = float(offset)

        df = pd.concat([df_equil, df_run], ignore_index=True)
        df = df.sort_values("Step").drop_duplicates(subset="Step", keep="first")
        df = df.reset_index(drop=True)

    df["time_ns"] = df["Step"] * TIMESTEP_FS * 1e-6
    boundary_time_ns = boundary_step * TIMESTEP_FS * 1e-6

    return df, boundary_time_ns


# -----------------------------------
# Density profile parsing
# -----------------------------------

@st.cache_data
def parse_chunk_profile(path_str):
    """Parse a fix ave/chunk output file. Returns a list of (timestep, df)
    tuples, one per time-block, or None if the file doesn't exist / is empty."""
    path = Path(path_str)
    if not path.exists():
        return None

    lines = path.read_text(errors="ignore").splitlines()

    comment_lines = [l for l in lines if l.strip().startswith("#")]
    header_cols = None
    if comment_lines:
        header_cols = comment_lines[-1].lstrip("#").split()

    data_lines = [l for l in lines if l.strip() and not l.strip().startswith("#")]

    blocks = []
    idx = 0
    while idx < len(data_lines):
        header_tokens = data_lines[idx].split()
        if len(header_tokens) in (2, 3):
            try:
                block_timestep = float(header_tokens[0])
                n_chunks = int(float(header_tokens[1]))
            except ValueError:
                idx += 1
                continue

            rows = []
            for k in range(1, n_chunks + 1):
                if idx + k >= len(data_lines):
                    break
                rows.append(data_lines[idx + k].split())

            if rows:
                width = len(rows[0])
                if header_cols and len(header_cols) == width:
                    cols = header_cols
                else:
                    cols = [f"col{c}" for c in range(width)]
                try:
                    block_df = pd.DataFrame(rows, columns=cols).astype(float)
                    blocks.append((block_timestep, block_df))
                except ValueError:
                    pass
            idx += n_chunks + 1
        else:
            idx += 1

    return blocks if blocks else None


def get_profile_in_window(folder, prefix, boundary_step, window_ns):
    """Load equil+run profile blocks for one species, stitch onto the same
    continuous timeline used for thermo data (run offset by boundary_step),
    and average together only the blocks whose timestep falls inside
    window_ns = (t_min, t_max) — the same window used for the flux fit.
    Falls back to the single nearest block if none fall inside the window."""
    folder = Path(folder)
    equil_blocks = parse_chunk_profile(str(folder / f"{prefix}profile_equil.dat"))
    run_blocks = parse_chunk_profile(str(folder / f"{prefix}profile_run.dat"))

    timed = []
    if equil_blocks:
        timed += [(ts * TIMESTEP_FS * 1e-6, df) for ts, df in equil_blocks]
    if run_blocks:
        timed += [((ts + boundary_step) * TIMESTEP_FS * 1e-6, df) for ts, df in run_blocks]

    if not timed:
        return None

    in_window = [df for t, df in timed if window_ns[0] <= t <= window_ns[1]]

    if not in_window:
        # nothing landed inside the window (e.g. very narrow window) —
        # fall back to the block closest to the window center
        center = (window_ns[0] + window_ns[1]) / 2
        timed_sorted = sorted(timed, key=lambda pair: abs(pair[0] - center))
        in_window = [timed_sorted[0][1]]

    if len(in_window) == 1:
        return in_window[0]

    stacked = pd.concat(in_window, keys=range(len(in_window)))
    return stacked.groupby(level=1).mean()


def find_density_column(df):
    candidates = [c for c in df.columns if "density" in c.lower()]
    if candidates:
        return candidates[0]
    return df.columns[-1]


def find_coord_column(df):
    candidates = [c for c in df.columns if c.lower().startswith("coord")]
    if candidates:
        return candidates[0]
    return df.columns[1] if len(df.columns) > 1 else df.columns[0]


def mass_density_to_molar(density_values, molar_mass, unit_mode):
    """Convert a mass-density series to molar concentration in mol/m^3."""
    if unit_mode == "g/cm³ (physical mass density)":
        return density_values * 1e6 / molar_mass
    elif unit_mode == "g/mol per Å³ (raw amu/Å³-style value)":
        return (density_values / molar_mass) * 1e30 / AVOGADRO
    else:
        return density_values


# -----------------------------------
# Sidebar
# -----------------------------------

st.sidebar.title("Options")

pore_size = st.sidebar.selectbox(
    "Pore size",
    list(MEMBRANE_FOLDER.keys()),
    index=1,
    help="Selects which membrane_1nm / membrane_2nm top-level folder to load cases from.",
)
base_folder = MEMBRANE_FOLDER[pore_size]

def case_path(name):
    """Full folder path for a case, under the selected membrane size."""
    return f"{base_folder}/{CASES[name]}"

selected = st.sidebar.multiselect(
    "Select gases/mixtures",
    list(CASES.keys()),
    default=["CO₂"]
)

smoothing = st.sidebar.slider(
    "Moving average window",
    min_value=1,
    max_value=1000,
    value=1,
    step=10
)

downsample = st.sidebar.slider(
    "Plot every Nth point",
    min_value=1,
    max_value=100,
    value=1
)

with st.sidebar.expander("Parsing assumptions"):
    st.markdown(
        """
        - `equil.log` / `run.log` are raw LAMMPS logs; thermo tables are
          auto-detected and concatenated.
        - `run.log` Step is offset by `equil.log`'s final Step so the
          timeline is continuous.
        - Density profile files are `fix ave/chunk` output; by default the
          **last** time-block in each file is used.
        - Mass density is converted to mol/m³ assuming LAMMPS real units
          (g/mol per Å³) by default — toggle available below if not.
        """
    )

# -----------------------------------
# Main title
# -----------------------------------

st.title("LAMMPS Gas Analysis")
st.caption(f"Pore size: **{pore_size}** — loading from `{base_folder}/`")

if not selected:
    st.warning("Select at least one gas/mixture.")
    st.stop()

# -----------------------------------
# Load thermo datasets
# -----------------------------------

datasets = {}
boundaries = {}

for name in selected:
    folder = case_path(name)
    df, boundary_ns = load_case_thermo(folder)

    if df is None:
        st.warning(f"No equil.log / run.log data found in '{folder}'.")
        continue

    datasets[name] = df
    boundaries[name] = boundary_ns

if len(datasets) == 0:
    st.stop()

# -----------------------------------
# Plot function
# -----------------------------------

def make_plot(column):
    fig, ax = plt.subplots(figsize=(4.5, 2.8))

    for name, df in datasets.items():
        if column not in df.columns:
            continue

        data = df
        if downsample > 1:
            data = data.iloc[::downsample]

        y = data[column]
        if smoothing > 1:
            y = y.rolling(window=smoothing, center=True, min_periods=1).mean()

        ax.plot(data["time_ns"], y, linewidth=1, label=name)

        # mark equil -> run boundary
        b = boundaries.get(name)
        if b is not None and b > 0:
            ax.axvline(b, color="gray", linestyle=":", linewidth=0.8, alpha=0.6)

    ax.set_xlabel("Time (ns)", fontsize=8)
    ax.set_ylabel(column, fontsize=8)
    ax.tick_params(axis="both", labelsize=7)
    ax.grid(True, alpha=0.3)

    if len(datasets) <= 6:
        ax.legend(fontsize=6)

    fig.tight_layout()
    return fig


# -----------------------------------
# Three plots side-by-side (totals)
# -----------------------------------

col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("v_na")
    st.pyplot(make_plot("v_na"))

with col2:
    st.subheader("v_ns")
    st.pyplot(make_plot("v_ns"))

with col3:
    st.subheader("v_nz")
    st.pyplot(make_plot("v_nz"))

st.caption("Dotted vertical lines mark the equil → run transition for each dataset.")

# -----------------------------------
# Per-species breakdown for mixtures
# -----------------------------------

mixture_selected = [name for name in datasets if CASES[name] in MIXTURE_COMPONENTS]

for name in mixture_selected:
    folder = CASES[name]
    species_list = MIXTURE_COMPONENTS[folder]
    df = datasets[name]

    with st.expander(f"Per-species breakdown — {name}"):
        cols = st.columns(3)
        for quantity, col in zip(["v_na", "v_ns", "v_nz"], cols):
            with col:
                st.markdown(f"**{quantity}**")
                fig, ax = plt.subplots(figsize=(4.5, 2.8))

                data = df
                if downsample > 1:
                    data = data.iloc[::downsample]

                if quantity in data.columns:
                    y_tot = data[quantity]
                    if smoothing > 1:
                        y_tot = y_tot.rolling(window=smoothing, center=True, min_periods=1).mean()
                    ax.plot(data["time_ns"], y_tot, linewidth=1.2, label="total", color="black")

                for sp in species_list:
                    sp_col = f"{quantity}_{sp}"
                    if sp_col in data.columns:
                        y_sp = data[sp_col]
                        if smoothing > 1:
                            y_sp = y_sp.rolling(window=smoothing, center=True, min_periods=1).mean()
                        ax.plot(data["time_ns"], y_sp, linewidth=1, label=SPECIES_LABEL.get(sp, sp))

                ax.set_xlabel("Time (ns)", fontsize=8)
                ax.set_ylabel(quantity, fontsize=8)
                ax.tick_params(axis="both", labelsize=7)
                ax.grid(True, alpha=0.3)
                ax.legend(fontsize=6)
                fig.tight_layout()
                st.pyplot(fig)

# -----------------------------------
# Information
# -----------------------------------

st.markdown("---")
st.write(f"Loaded datasets: {len(datasets)}")
st.write(f"Smoothing window: {smoothing}")
st.write(f"Downsampling factor: {downsample}")

# -----------------------------------
# Molar Flux & Density Profile Analysis (per component)
# -----------------------------------

st.markdown("---")
st.header("Molar Flux & Density Profile Analysis")

flux_case = st.selectbox("Dataset", list(datasets.keys()))
df_flux = datasets[flux_case]
flux_case_subfolder = CASES[flux_case]   # e.g. "co2" or "mixture_cn" — used for MIXTURE_COMPONENTS lookups
flux_folder = case_path(flux_case)       # e.g. "membrane_2nm/co2" — used for actual file loading

area_a2 = st.number_input(
    "Membrane area (Å²)",
    value=MEMBRANE_PORE_AREA_A2[pore_size],
    step=100.0,
    help="Simulation membrane area used to compute area-normalized flux. "
         "Defaults to the pore area for the selected pore size, but can be overridden.",
    key=f"area_a2_{pore_size}",
)
area_m2 = area_a2 * 1e-20

tmin = float(df_flux["time_ns"].min())
tmax = float(df_flux["time_ns"].max())

window = st.slider(
    "Fitting / averaging window (ns)",
    min_value=tmin,
    max_value=tmax,
    value=(tmin, tmax),
    help="Used both for the flux linear regression AND to select which "
         "density-profile time-blocks get averaged together.",
)

col_a, col_b = st.columns(2)
with col_a:
    unit_mode = st.selectbox(
        "Profile density input units",
        [
            "g/cm³ (physical mass density)",
            "g/mol per Å³ (raw amu/Å³-style value)",
        ],
        help=(
            "For LAMMPS 'units real', the built-in density unit type is "
            "gram/cm^dim, so fix ave/chunk ... density/mass already reports "
            "physical g/cm³ — use that (default) unless you've customized "
            "the compute to output raw per-atom mass without LAMMPS's "
            "density unit conversion."
        ),
    )
with col_b:
    coord_unit = st.radio("Position axis units", ["Å", "nm"], horizontal=True)

# raw Step offset for this case (needed to align profile block timesteps
# with the same continuous timeline as the thermo data)
boundary_ns = boundaries.get(flux_case) or 0.0
boundary_step = boundary_ns / (TIMESTEP_FS * 1e-6)

# one flux+density analysis per component: pure gas -> just v_nz / profile.dat
# mixture -> v_nz_<species> / <species>_profile.dat for EACH component
if flux_case_subfolder in MIXTURE_COMPONENTS:
    targets = [(sp, f"{sp}_", f"v_nz_{sp}") for sp in MIXTURE_COMPONENTS[flux_case_subfolder]]
else:
    targets = [(flux_case_subfolder, "", "v_nz")]

mask = (df_flux["time_ns"] >= window[0]) & (df_flux["time_ns"] <= window[1])
sub = df_flux.loc[mask].copy()

for species_key, prefix, flux_col in targets:
    st.subheader(SPECIES_LABEL.get(species_key, species_key))

    if flux_col not in df_flux.columns:
        st.warning(f"Column '{flux_col}' not found in this dataset's log files.")
        continue

    area_flux = None       # mol / (m^2 s), set in the flux column below
    g_slope_SI = None      # dC/dx in mol/m^4, set in the profile column below

    flux_plot_col, profile_plot_col = st.columns(2)

    # ---- flux linear regression ----
    with flux_plot_col:
        if len(sub) < 3:
            st.warning("Too few points in selected time window.")
        else:
            x_ns = sub["time_ns"].values
            y = sub[flux_col].values
            x_s = x_ns * 1e-9

            fit = linregress(x_s, y)
            slope, intercept, r2 = fit.slope, fit.intercept, fit.rvalue ** 2
            y_fit = slope * x_s + intercept

            molecular_flux = slope
            molar_flux = slope / AVOGADRO
            area_flux = molar_flux / area_m2

            m1, m2 = st.columns(2)
            m1.metric("Flux (mol/s)", f"{molar_flux:.3e}")
            m2.metric("Flux (mol m⁻² s⁻¹)", f"{area_flux:.3e}")
            m3, m4 = st.columns(2)
            m3.metric("Slope (molecules/s)", f"{molecular_flux:.3e}")
            m4.metric("R²", f"{r2:.5f}")

            fig, ax = plt.subplots(figsize=(4.5, 3.2))
            ax.plot(x_ns, y, linewidth=1.3, label=flux_col)
            ax.plot(x_ns, y_fit, "--", linewidth=1.8, label="Linear fit")
            ax.set_xlabel("Time (ns)", fontsize=8)
            ax.set_ylabel(flux_col, fontsize=8)
            ax.tick_params(axis="both", labelsize=7)
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=7)
            fig.tight_layout()
            st.pyplot(fig)

    # ---- density profile, averaged over the SAME time window ----
    with profile_plot_col:
        molar_mass = MOLAR_MASS.get(species_key)
        profile = get_profile_in_window(flux_folder, prefix, boundary_step, window)

        if profile is None:
            st.warning(f"No profile_equil.dat / profile_run.dat found for '{prefix}' in '{flux_folder}'.")
        else:
            coord_col = find_coord_column(profile)
            dens_col = find_density_column(profile)

            x = profile[coord_col].values
            if coord_unit == "nm":
                x = x / 10.0
            y_molar = mass_density_to_molar(profile[dens_col].values, molar_mass, unit_mode)

            xmin, xmax = float(x.min()), float(x.max())
            xwin = st.slider(
                "Position window for dC/dx",
                min_value=xmin,
                max_value=xmax,
                value=(xmin, xmax),
                key=f"xwin_{flux_case}_{species_key}",
            )

            fig, ax = plt.subplots(figsize=(4.5, 3.2))
            ax.plot(x, y_molar, linewidth=1.3, color="tab:blue", label="C(x)")

            xmask = (x >= xwin[0]) & (x <= xwin[1])
            g_r2 = None
            if xmask.sum() >= 3:
                gfit = linregress(x[xmask], y_molar[xmask])
                g_slope, g_intercept, g_r2 = gfit.slope, gfit.intercept, gfit.rvalue ** 2
                x_line = x[xmask]
                y_line = g_slope * x_line + g_intercept
                ax.plot(x_line, y_line, "--", linewidth=1.8, color="tab:red", label="dC/dx fit")

                conv = 1e10 if coord_unit == "Å" else 1e9  # -> per meter
                g_slope_SI = g_slope * conv
            else:
                st.warning("Too few points in selected position window.")

            ax.set_xlabel(f"Position ({coord_unit})", fontsize=8)
            ax.set_ylabel("Concentration (mol/m³)", fontsize=8)
            ax.tick_params(axis="both", labelsize=7)
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=7)
            fig.tight_layout()
            st.pyplot(fig)

            if g_slope_SI is not None:
                st.metric("dC/dx (mol·m⁻⁴)", f"{g_slope_SI:.3e}")
                st.caption(f"R² = {g_r2:.5f}")

    # ---- diffusivity: D = flux / (dC/dx), Fick's law sign convention ----
    if area_flux is not None and g_slope_SI:
        diffusivity = -area_flux / g_slope_SI  # J = -D dC/dx  ->  D = -J/(dC/dx)
        st.metric("Diffusivity D = −Flux / (dC/dx)  (m² s⁻¹)", f"{diffusivity:.3e}")
        st.caption(
            "Sign follows Fick's first law (J = −D·dC/dx). If this comes out "
            "negative, the flux and gradient windows likely describe transport "
            "in opposite directions — check the sign of the flux and dC/dx above."
        )

    st.markdown("")  # small spacer between species
