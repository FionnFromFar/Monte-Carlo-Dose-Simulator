import os
import numpy as np
import matplotlib.pyplot as plt

def get_continuous_spectrum_energy(E_max):
    """
    Samples a continuous Bremsstrahlung energy distribution based on the provided E_max.
    """
    peak_energy = E_max / 3.0
    max_prob = peak_energy * (E_max - peak_energy)**2
    
    while True:
        E_guess = np.random.uniform(0.1, E_max)
        P_guess = (E_guess * (E_max - E_guess)**2) / max_prob
        
        if np.random.uniform(0.0, 1.0) < P_guess:
            return E_guess

def sample_compton_angle(E):
    """
    Energy-weighted forward biased compton deflection angle in radians
    Basically Higher energy -> smaller average deflection making the beam more forward peaked
    """
    scale = 0.65 / (1.0 + 0.35 * E)
    theta = abs(np.random.normal(0.0, scale))
    return min(theta, np.pi * 0.85)

def rotate_direction(u_x, u_z, theta, sign):
    """
    rotates 2D direction cosine (u_x, u_z) by +/- theta and then renormalises
    """
    cos_t = np.cos(theta)
    sin_t = np.sin(theta) * sign
    new_ux = u_x * cos_t - u_z * sin_t
    new_uz = u_x * sin_t + u_z * cos_t
    norm = np.hypot(new_ux, new_uz)
    if norm > 0.0:
        return new_ux / norm, new_uz / norm
    return 0.0, 1.0

def get_tissue_properties(z, x, phantom_depth, phantom_width, use_anatomy=True, skin_thickness=0.6, bone_thickness=2.0):
    """
    Returns the tissue name, density scale and pe scale for the 2D phantom coordinates
    Aiming to simulate the phantom to be like the image in Figures/V2 where:
        - skin is on the top, bottom and right edges
        - Bone/ribs are a thicker layer just beyond the skin
        - soft tissue (muscles or organs) are everywhere else
    """
    if not use_anatomy:
        return "water", 1.0, 1.0

    half_width = phantom_width / 2.0
    right_edge = half_width - skin_thickness
    bone_inner_x = right_edge - bone_thickness
    bone_top_inner_z = skin_thickness + bone_thickness
    bone_bottom_inner_z = phantom_depth - skin_thickness - bone_thickness

    #outer skin rim: around the right edge only
    top_skin = z < skin_thickness
    bottom_skin = z > (phantom_depth - skin_thickness)
    right_skin = x > right_edge
    if top_skin or bottom_skin or right_skin:
        return "skin", 1.09, 1.15

    #'ribcage': just inside the skin
    right_half_mask = x > 0.0
    top_bone = (z < bone_top_inner_z) and right_half_mask
    bottom_bone = (z > bone_bottom_inner_z) and right_half_mask
    right_bone = x > bone_inner_x
    if top_bone or bottom_bone or right_bone:
        return "bone", 1.65, 3.5

    #soft tissue/muscle: everwhere else
    return "muscle", 1.05, 1.05


def run_monte_carlo_pdd(
    num_particles=100000, 
    phantom_depth=30.0,
    phantom_width=30.0,
    field_size=10.0, 
    num_bins=60, 
    E_max=12.0,
    gantry_angles=None,
    use_anatomy=True,
):
    bin_width_x = phantom_width / num_bins
    bin_width_z = phantom_depth / num_bins
    dose_grid = np.zeros((num_bins, num_bins))

    z_edges = np.linspace(0, phantom_depth, num_bins + 1)
    z_centers = (z_edges[:-1] + z_edges[1:]) / 2.0
    dose_profile = np.zeros(num_bins)

    half_field = field_size / 2.0
    half_width = phantom_width / 2.0
    
    for i in range(num_particles):
        if gantry_angles is None:
            #initially just the same as the single beam
            z = 0.0
            x = np.random.uniform(-half_field, half_field)
            u_x, u_z = 0.0, 1.0
        else:
            #creating an isocenter in the middle of the phantom
            z_iso = phantom_depth / 2.0
            x_iso = 0.0
            radius = min(phantom_width, phantom_depth) / 2.0 - 0.01

            if gantry_angles == "full_arc":
                alpha = np.random.uniform(0.0, 2.0 * np.pi)
            elif isinstance(gantry_angles, tuple) and gantry_angles[0] == "arc_deg":
                start_deg, end_deg = gantry_angles[1], gantry_angles[2]
                if end_deg < start_deg:
                    end_deg += 360.0
                alpha = np.deg2rad(np.random.uniform(start_deg, end_deg))
            else:
                alpha = np.deg2rad(np.random.choice(gantry_angles))

            #central ray pointing inwards towards the isocenter
            u_x = -np.sin(alpha)
            u_z = np.cos(alpha)

            #perpendicular bisectors for finite field width
            perp_x = np.cos(alpha)
            perp_z = np.sin(alpha)
            lat_offset = np.random.uniform(-half_field, half_field)

            #initial start position at surface of rotated beam
            x = x_iso - radius * u_x + lat_offset * perp_x
            z = z_iso - radius * u_z + lat_offset * perp_z


        E = get_continuous_spectrum_energy(E_max)
        
        x = np.clip(x, -half_width + 1e-6, half_width - 1e-6)
        z = np.clip(z, 1e-6, phantom_depth - 1e-6)
        
        while 0.0 <= z < phantom_depth and -half_width <= x < half_width and E > 0.02:
            _, density_scale, _ = get_tissue_properties(
                z, x, phantom_depth, phantom_width, use_anatomy=use_anatomy
            )
            mu = (0.12 + 0.05 / (E + 0.1)) * density_scale
            xi = np.random.uniform(0.0001, 1.0)
            s = -np.log(xi) / mu

            z += s * u_z
            x += s * u_x
            
            if 0.0 <= z < phantom_depth and -half_width <= x < half_width:
                _, density_scale, pe_scale = get_tissue_properties(
                    z, x, phantom_depth, phantom_width, use_anatomy=use_anatomy
                )

                pe_prob = (0.06 / (E + 0.05)) * pe_scale
                pe_prob = np.clip(pe_prob, 0.05, 0.90)
                
                interaction_roll = np.random.uniform(0.0, 1.0)
                if interaction_roll < pe_prob or E < 0.1:
                    deposited_energy = E
                    E_for_electron = E  
                    E = 0.0  
                else:
                    transfer_fraction = np.random.uniform(0.2, 0.65)
                    deposited_energy = E * transfer_fraction
                    E_for_electron = deposited_energy 
                    E -= deposited_energy
                    
                    theta = sample_compton_angle(E)
                    sign = -1.0 if np.random.uniform() < 0.5 else 1.0
                    u_x, u_z = rotate_direction(u_x, u_z, theta, sign)
                
                # Energy-Coupled Electron Shift
                electron_range_scale = 0.3 * E_for_electron
                delta_s = np.random.exponential(scale=electron_range_scale)
                z_dose = z + delta_s * u_z
                x_dose = x + delta_s * u_x

                z_idx = int(z_dose / bin_width_z)
                x_idx = int((x_dose + half_width) / bin_width_x)

                if 0 <= z_idx < num_bins and 0 <= x_idx < num_bins:
                    dose_grid[z_idx, x_idx] += deposited_energy

                z_pdd_idx = int(z_dose / bin_width_z)
                if 0 <= z_pdd_idx < num_bins:
                    dose_profile[z_pdd_idx] += deposited_energy

                if E == 0.0:
                    break
            else:
                break

    #normalisation of the grid           
    max_dose = np.max(dose_grid)
    if max_dose > 0:
        dose_grid_percent = (dose_grid / max_dose) * 100
    else:
        dose_grid_percent = dose_grid

    #extracting the middle 3 columns for a central axis PDD to reduce noise
    center_idx = dose_grid_percent.shape[1] // 2
    pdd_curve = np.mean(dose_grid_percent[:, center_idx - 1:center_idx + 2], axis=1)

    #renormalise to make sure its own d_max is 100%
    if np.max(pdd_curve) > 0:
              pdd_curve = (pdd_curve / np.max(pdd_curve)) * 100
        
    return z_centers, pdd_curve, dose_grid_percent


# --- Output folders ---
heatmap_dir = os.path.join('Figures', 'V2', 'Heatmaps')
os.makedirs(heatmap_dir, exist_ok=True)

# Switching to single 12 Mev energy beam
E_max = 12.0
phantom_depth = 30.0
phantom_width = 30.0
half_width = phantom_width / 2.0

runs = [
    ("right_arc", ("arc_deg", 45, 135), "Heatmap_12MV_right_arc.png"),
    ("right_bottom", [90, 180], "Heatmap_12MV_right_bottom.png"),
    ("bottom_to_right_arc", ("arc_deg", 90, 180), "Heatmap_12MV_bottom_to_right_arc.png"),
    ("right_top", [0, 90], "Heatmap_12MV_right_top.png"),
    ("top_to_right_arc", ("arc_deg", 0, 90), "Heatmap_12MV_top_to_right_arc.png"),
]

# --- Heatmap plotting and saving ---
for label, angles, filename in runs:
    print(f"Simulating {E_max} MV ({label})...")
    _, _, dose_grid_percent = run_monte_carlo_pdd(
        phantom_depth=phantom_depth,
        phantom_width=phantom_width,
        E_max=E_max,
        gantry_angles=angles,
        use_anatomy=True,
    )

    plt.figure(figsize=(8, 6))
    plt.imshow(
        dose_grid_percent,
        extent=[-half_width, half_width, phantom_depth, 0],
        aspect="auto",
        cmap="inferno",
        vmin=0,
        vmax=100,
    )
    plt.colorbar(label="Relative Dose (%)")
    plt.title(f"2D Dose Heatmap ({label}) - {int(E_max)} MV", fontsize=13, fontweight="bold")
    plt.xlabel("Lateral Position X (cm)", fontsize=12)
    plt.ylabel("Depth Z (cm)", fontsize=12)
    plt.tight_layout()

    heatmap_path = os.path.join(heatmap_dir, filename)
    plt.savefig(heatmap_path, dpi=300)
    plt.close()