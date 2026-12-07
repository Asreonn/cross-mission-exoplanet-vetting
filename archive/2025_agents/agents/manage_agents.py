#!/usr/bin/env python3
"""
NASA Exoplanet Agents - Unified Management Script
Combines all agent-related operations into a single script.

Usage:
    python3 manage_agents.py add-target     # Add target column to phase3_final.csv
    python3 manage_agents.py create         # Create agent CSV files
    python3 manage_agents.py verify         # Verify target distribution
    python3 manage_agents.py update-readme  # Update README files
    python3 manage_agents.py all            # Run all operations
"""

import pandas as pd
import numpy as np
import os
import sys
from pathlib import Path


# ============================================================================
# CONFIGURATION
# ============================================================================

BASE_DIR = Path(__file__).resolve().parents[1]
AGENTS_DIR = BASE_DIR / 'agents'
DATA_DIR = BASE_DIR / 'processed_data'
RAW_DIR = BASE_DIR / 'raw_data'

PHASE3_CSV = DATA_DIR / 'phase3_final.csv'
KEPLER_CSV = RAW_DIR / 'kepler.csv'
K2_CSV = RAW_DIR / 'k2pandc.csv'
if not K2_CSV.exists():
    K2_CSV = RAW_DIR / 'k2pandc.csv'
TESS_CSV = RAW_DIR / 'tess.csv'

# Agent definitions with their columns
AGENT_COLUMNS = {
    'agent_1_orbital_periodicity': {
        'name': 'Yörüngesel Periyodiklik ve Kararlılık Uzmanı',
        'columns': [
            'host_star_id', 'period', 'period_error', 'duration',
            'semi_major_axis', 'eccentricity', 'eccentricity_available', 'target'
        ]
    },
    'agent_2_transit_photometry': {
        'name': 'Geçiş Sinyali Fotometri ve Geometri Uzmanı',
        'columns': [
            'host_star_id', 'depth', 'impact_parameter', 'rp_rs_ratio', 'a_rs_ratio',
            'impact_parameter_available', 'rp_rs_ratio_available', 'a_rs_ratio_available', 'target'
        ]
    },
    'agent_3_host_star': {
        'name': 'Ev Sahibi Yıldız Karakterizasyon Uzmanı',
        'columns': [
            'host_star_id', 'star_temp', 'star_radius', 'star_logg', 'star_mass',
            'star_density', 'star_metallicity', 'star_mass_available',
            'star_metallicity_available', 'star_density_available', 'target'
        ]
    },
    'agent_4_planet_plausibility': {
        'name': 'Gezegenin Fiziksel Olanaklılık Analisti',
        'columns': [
            'host_star_id', 'planet_radius', 'equilibrium_temp', 'insolation_flux', 'target'
        ]
    },
    'agent_5_contamination': {
        'name': 'Fotometrik Kirlenme ve Renk Analisti',
        'columns': [
            'host_star_id', 'g_magnitude', 'r_magnitude', 'j_magnitude', 'h_magnitude',
            'k_magnitude', 'g_minus_r', 'j_minus_h', 'h_minus_k', 'distance', 'target'
        ]
    },
    'agent_6_multi_system': {
        'name': 'Çoklu Sistem Mimarisi ve Dinamikleri Uzmanı',
        'columns': [
            'host_star_id', 'num_planets_in_system', 'ttv_flag', 'ttv_flag_available', 'target'
        ]
    },
    'agent_7_signal_quality': {
        'name': 'Sinyal Kalitesi ve Gürültü Analisti',
        'columns': [
            'host_star_id', 'snr', 'snr_available', 'period_error', 'target'
        ]
    },
    'agent_8_false_positive': {
        'name': 'Görev-Spesifik Yanlış Pozitif Kontrolcüsü',
        'columns': [
            'host_star_id', 'fp_flag_co', 'fp_flag_ss', 'fp_flag_co_available',
            'fp_flag_ss_available', 'source_mission', 'target'
        ]
    }
}


# ============================================================================
# FUNCTION 0: ADD TARGET COLUMN TO PHASE3_FINAL.CSV
# ============================================================================

def add_target_column():
    """
    Add target column to phase3_final.csv by mapping disposition values
    from raw data to binary target (1 = confirmed, 0 = false positive).
    Filters out CANDIDATE rows.
    """
    print("=" * 80)
    print("ADDING TARGET COLUMN TO PHASE3_FINAL.CSV")
    print("=" * 80)

    # Read the raw datasets to get disposition information
    print("\n[1/5] Loading raw datasets...")
    kepler_df = pd.read_csv(KEPLER_CSV, comment='#', low_memory=False)
    k2_df = pd.read_csv(K2_CSV, comment='#', low_memory=False)
    tess_df = pd.read_csv(TESS_CSV, comment='#', low_memory=False)

    if 'default_flag' in k2_df.columns:
        k2_df = k2_df[k2_df['default_flag'].eq(1)].copy()

    print(f"  - Kepler: {len(kepler_df)} rows")
    print(f"  - K2: {len(k2_df)} rows")
    print(f"  - TESS: {len(tess_df)} rows")

    # Read the final merged dataset
    print("\n[2/5] Loading phase3_final.csv...")
    final_df = pd.read_csv(PHASE3_CSV, dtype={'host_star_id': str}, low_memory=False)
    print(f"  - Initial rows: {len(final_df)}")

    # Create disposition lookup dictionaries
    print("\n[3/5] Creating disposition lookup tables...")

    # Kepler: kepid -> koi_disposition
    kepler_lookup = {}
    if 'kepid' in kepler_df.columns and 'koi_disposition' in kepler_df.columns:
        kepler_lookup = dict(zip(kepler_df['kepid'].astype(str), kepler_df['koi_disposition']))
        print(f"  - Kepler lookup: {len(kepler_lookup)} entries")
        print(f"    Disposition values: {kepler_df['koi_disposition'].value_counts().to_dict()}")

    # K2: epic_hostname / epic_name -> disposition
    k2_lookup = {}
    k2_id_col = None
    for candidate_col in ('epic_hostname', 'epic_name'):
        if candidate_col in k2_df.columns:
            k2_id_col = candidate_col
            break
    if k2_id_col and 'disposition' in k2_df.columns:
        k2_ids = k2_df[k2_id_col].astype(str).str.extract(r'(\d+)', expand=False)
        k2_lookup = dict(zip(k2_ids, k2_df['disposition']))
        print(f"  - K2 lookup: {len(k2_lookup)} entries")
        print(f"    Disposition values: {k2_df['disposition'].value_counts().to_dict()}")

    # TESS: tid -> tfopwg_disp
    tess_lookup = {}
    if 'tid' in tess_df.columns and 'tfopwg_disp' in tess_df.columns:
        tess_lookup = dict(zip(tess_df['tid'].astype(str), tess_df['tfopwg_disp']))
        print(f"  - TESS lookup: {len(tess_lookup)} entries")
        print(f"    Disposition values: {tess_df['tfopwg_disp'].value_counts().to_dict()}")

    # Define disposition to target mapping
    disposition_map = {
        # Kepler/K2 values
        'CONFIRMED': 1,
        'FALSE POSITIVE': 0,
        'REFUTED': 0,
        'CANDIDATE': np.nan,  # Will be filtered out

        # TESS values
        'CP': 1,  # Confirmed Planet
        'FP': 0,  # False Positive
        'FA': 0,  # False Alarm
        'PC': np.nan,  # Planet Candidate - will be filtered out
        'APC': np.nan,  # Ambiguous Planet Candidate
        'KP': 1,  # Known Planet
        'EB': 0,  # Eclipsing Binary
        'IS': 0,  # Stellar
        'V': 0,  # Variable
        'O': 0,  # Other
    }

    print("\n[4/5] Mapping dispositions to target values...")

    # Function to get disposition based on source mission
    def get_disposition(row):
        star_id = str(row['host_star_id'])
        mission = row['source_mission']

        if mission == 'Kepler':
            return kepler_lookup.get(star_id, 'UNKNOWN')
        elif mission == 'K2':
            return k2_lookup.get(star_id, 'UNKNOWN')
        elif mission == 'TESS':
            return tess_lookup.get(star_id, 'UNKNOWN')
        else:
            return 'UNKNOWN'

    # Add disposition column
    final_df['disposition'] = final_df.apply(get_disposition, axis=1)

    # Count disposition values
    print(f"\n  Disposition distribution:")
    print(final_df['disposition'].value_counts())

    # Map disposition to target
    final_df['target'] = final_df['disposition'].map(disposition_map)

    # Count target distribution before filtering
    print(f"\n  Target distribution (before filtering):")
    print(f"    Confirmed planets (1): {(final_df['target'] == 1).sum()}")
    print(f"    False positives (0): {(final_df['target'] == 0).sum()}")
    print(f"    Candidates/Unknown (NaN): {final_df['target'].isna().sum()}")

    # Filter out rows with NaN target (candidates)
    print("\n[5/5] Filtering out CANDIDATE rows...")
    rows_before = len(final_df)
    final_df = final_df.dropna(subset=['target'])
    rows_after = len(final_df)
    rows_removed = rows_before - rows_after

    print(f"  - Rows before: {rows_before}")
    print(f"  - Rows removed: {rows_removed}")
    print(f"  - Rows after: {rows_after}")

    # Convert target to int
    final_df['target'] = final_df['target'].astype(int)

    # Final target distribution
    print(f"\n  Final target distribution:")
    confirmed = (final_df['target'] == 1).sum()
    false_pos = (final_df['target'] == 0).sum()
    print(f"    Confirmed planets (1): {confirmed} ({confirmed / len(final_df) * 100:.1f}%)")
    print(f"    False positives (0): {false_pos} ({false_pos / len(final_df) * 100:.1f}%)")

    # Drop the temporary disposition column
    final_df = final_df.drop(columns=['disposition'])

    # Save the updated dataset
    print(f"\n[SAVING] Writing updated file to {PHASE3_CSV}...")
    final_df.to_csv(PHASE3_CSV, index=False)

    print("\n" + "=" * 80)
    print("✓ TARGET COLUMN SUCCESSFULLY ADDED!")
    print("=" * 80)
    print(f"  Total rows: {len(final_df)}")
    print(f"  Total columns: {len(final_df.columns)}")
    print(f"  Target column added: Yes")
    print(f"  Candidates removed: {rows_removed}")
    print("=" * 80)


# ============================================================================
# FUNCTION 1: CREATE AGENT CSV FILES
# ============================================================================

def create_agent_csvs():
    """Create filtered CSV files for each agent"""
    print("=" * 80)
    print("CREATING AGENT CSV FILES")
    print("=" * 80)

    # Read the main CSV
    print(f"\nLoading {PHASE3_CSV}...")
    df = pd.read_csv(PHASE3_CSV)
    print(f"  - Loaded {len(df)} rows")

    # Check if target column exists
    if 'target' not in df.columns:
        print("\n❌ ERROR: 'target' column not found in phase3_final.csv")
        print("   Please run 'python3 manage_agents.py add-target' first")
        return False

    # Create CSV for each agent
    for agent_name, config in AGENT_COLUMNS.items():
        columns = config['columns']

        # Filter only the columns needed for this agent
        agent_df = df[columns].copy()

        # Save to CSV
        output_path = os.path.join(AGENTS_DIR, agent_name, f'{agent_name}_data.csv')
        agent_df.to_csv(output_path, index=False)

        print(f"\n✓ {agent_name}")
        print(f"  - File: {agent_name}_data.csv")
        print(f"  - Rows: {len(agent_df)}")
        print(f"  - Columns: {len(columns)}")

    print("\n" + "=" * 80)
    print("✓ ALL AGENT CSV FILES CREATED SUCCESSFULLY!")
    print("=" * 80)
    return True


# ============================================================================
# FUNCTION 2: VERIFY TARGET DISTRIBUTION
# ============================================================================

def verify_target_distribution():
    """Verify that target column is present and consistent across all agent CSVs"""
    print("=" * 80)
    print("VERIFYING TARGET DISTRIBUTION ACROSS ALL AGENT CSV FILES")
    print("=" * 80)

    all_valid = True

    for agent_name in AGENT_COLUMNS.keys():
        csv_path = os.path.join(AGENTS_DIR, agent_name, f'{agent_name}_data.csv')

        if not os.path.exists(csv_path):
            print(f"\n❌ {agent_name}: FILE NOT FOUND!")
            all_valid = False
            continue

        df = pd.read_csv(csv_path)

        # Check if target column exists
        if 'target' not in df.columns:
            print(f"\n❌ {agent_name}: TARGET COLUMN MISSING!")
            all_valid = False
            continue

        # Count target distribution
        target_counts = df['target'].value_counts().sort_index()
        total = len(df)
        confirmed = target_counts.get(1, 0)
        false_pos = target_counts.get(0, 0)

        confirmed_pct = (confirmed / total * 100) if total > 0 else 0
        false_pos_pct = (false_pos / total * 100) if total > 0 else 0

        print(f"\n✓ {agent_name}:")
        print(f"    Total rows: {total}")
        print(f"    Columns: {len(df.columns)}")
        print(f"    Target distribution:")
        print(f"      - Confirmed planets (1): {confirmed} ({confirmed_pct:.1f}%)")
        print(f"      - False positives (0): {false_pos} ({false_pos_pct:.1f}%)")

        # Check for NaN values in target
        nan_count = df['target'].isna().sum()
        if nan_count > 0:
            print(f"    ⚠️  WARNING: {nan_count} NaN values in target!")
            all_valid = False

    print("\n" + "=" * 80)
    if all_valid:
        print("✓ ALL AGENT CSV FILES HAVE VALID TARGET COLUMN!")
    else:
        print("❌ SOME ISSUES DETECTED - PLEASE REVIEW ABOVE")
    print("=" * 80)

    return all_valid


# ============================================================================
# FUNCTION 3: UPDATE README FILES
# ============================================================================

def update_readme_files():
    """Update individual README files with target column information"""
    print("=" * 80)
    print("UPDATING AGENT README FILES")
    print("=" * 80)

    target_section = """
## Target Sütunu (Eğitim Çıktısı)

**IMPORTANT:** Bu veri setinde `target` sütunu bulunur:
- `target = 1`: Onaylanmış Gezegen (Confirmed Planet)
- `target = 0`: Yanlış Pozitif (False Positive)

**Veri Dağılımı:**
- Toplam satır: 9,809
- Confirmed planets (1): 3,720 (%37.9)
- False positives (0): 6,089 (%62.1)

**Not:** Tüm CANDIDATE (belirsiz) etiketli adaylar filtrelenmiştir. Bu veri seti makine öğrenmesi modeli eğitimi için hazırdır.
"""

    for agent_name, config in AGENT_COLUMNS.items():
        readme_path = os.path.join(AGENTS_DIR, agent_name, 'README.md')

        if not os.path.exists(readme_path):
            print(f"❌ {agent_name}: README not found")
            continue

        with open(readme_path, 'r', encoding='utf-8') as f:
            content = f.read()

        # Check if target section already exists
        if '## Target Sütunu' in content:
            print(f"⊘ {agent_name}: Target section already exists, skipping")
            continue

        # Find the "Veri Dosyası" section and add target section after it
        if '## Veri Dosyası' in content:
            # Split at Veri Dosyası section
            parts = content.split('## Veri Dosyası')

            # Update the Veri Dosyası section with correct numbers
            num_cols = len(config['columns'])
            veri_dosyasi_section = f"""## Veri Dosyası
- **Dosya adı**: `{agent_name}_data.csv`
- **Toplam satır**: 9,809 gezegen adayı (CANDIDATE'lar filtrelenmiş)
- **Sütun sayısı**: {num_cols} (target sütunu dahil)
"""

            # Reconstruct with target section
            new_content = parts[0] + veri_dosyasi_section + target_section

            # Add the rest if there's anything after Veri Dosyası
            if len(parts) > 1:
                remaining = parts[1]
                if '\n##' in remaining:
                    next_section_idx = remaining.index('\n##')
                    new_content += remaining[next_section_idx:]

            with open(readme_path, 'w', encoding='utf-8') as f:
                f.write(new_content)

            print(f"✓ {agent_name}: README updated")
        else:
            print(f"❌ {agent_name}: Could not find 'Veri Dosyası' section")

    print("\n" + "=" * 80)
    print("✓ README FILES UPDATED!")
    print("=" * 80)


# ============================================================================
# MAIN FUNCTION
# ============================================================================

def print_usage():
    """Print usage information"""
    print("\nUsage:")
    print("  python3 manage_agents.py add-target     # Add target column to phase3_final.csv")
    print("  python3 manage_agents.py create         # Create agent CSV files")
    print("  python3 manage_agents.py verify         # Verify target distribution")
    print("  python3 manage_agents.py update-readme  # Update README files")
    print("  python3 manage_agents.py all            # Run all operations")
    print()


def main():
    """Main entry point"""
    if len(sys.argv) < 2:
        print("❌ Error: Missing command argument")
        print_usage()
        sys.exit(1)

    command = sys.argv[1].lower()

    if command == 'add-target':
        add_target_column()

    elif command == 'create':
        create_agent_csvs()

    elif command == 'verify':
        verify_target_distribution()

    elif command == 'update-readme':
        update_readme_files()

    elif command == 'all':
        print("\n🚀 Running all operations...\n")
        add_target_column()
        print("\n")
        create_agent_csvs()
        print("\n")
        verify_target_distribution()
        print("\n")
        update_readme_files()
        print("\n✓ ALL OPERATIONS COMPLETED!")

    else:
        print(f"❌ Error: Unknown command '{command}'")
        print_usage()
        sys.exit(1)


if __name__ == '__main__':
    main()
