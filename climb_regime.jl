#=########################################################################################
# DESCRIPTION
    Simulation of a Clark Y 3 bladed 180 cm propeller.
    - climb regime (climb_regime.jl)

    This script is based on "Simulation of an APC Thin-Electric 10x7 propeller
    (two bladed rotor, 10-inch diameter)" by Eduardo J. Alvarez (edoalvarez.com).

    This script is part 1 of propeller simulation for Bachelor's Thesis
    "Modelling the aerodynamic characteristics of variable pitch propeller"
    at Faculty of Transport and Traffic Sciences of University in Zagreb.

    It is used to run a FlowUnsteady simulation of a representative propeller in
    climb regime, simulating a SEP aeroplane after T/O climb at maximum continuous power
    at 1000 ft pressure altitude

    Representative propeller simulation is based on Diamond Aircraft DA40-180 with
    Lycoming IO-360-A1M engine paired with MT-Propeller MTV-12 propeller. Data is not
    necessary exact and this simulation is not experimentally confirmed nor is required
    to be so.

# AUTHORSHIP
    * Author                : Alen Jakupek Strbad
    * E-mail                : a.j.strbad@gmail.com (0135260246@fpz.hr)
    * Created               : Jul 2026
    * Last updated          : Aug 2026
    * Licence               : MIT
=#########################################################################################

script_start_time = time_ns()               # Start total script runtime in nanoseconds

import FLOWUnsteady as uns                  # FLOWUnsteady
import FLOWVLM as vlm                       # Vortex Lattice Method
import FLOWVPM as vpm                       # Vortex Particle Method
using DelimitedFiles                        # For reading CSV files
using Statistics                            # For calculating mean values
using Printf                                # For formatted printing

const PRINT_WIDTH = 80                      # Print width for console output

function print_header(title)                # Prints a header with a title
    println()                               # Empty line
    println(repeat("═", PRINT_WIDTH))       # Top header line
    println("  ", title)                    # Title
    println(repeat("─", PRINT_WIDTH))       # Bottom header line
    
end

function print_item(label, value)                   # Prints a label and value
    @printf("  %-32s %s\n", label * ":", value)     # in a formatted way
                                                    # %-32s means left-aligned string
end                                                 # width 32 characters, %s means string

function format_runtime(seconds)
    hours       = floor(Int, seconds/3600)
    minutes     = floor(Int, (seconds % 3600)/60)
    seconds     = seconds % 60

    return @sprintf("%d h %02d min %04.1f s",
                    hours, minutes, seconds)

end

# ------------ REGIME DEFINITION ---------------------------------------------------------

run_name        = "climb_regime_02"         # Name of this simulation

save_path       = joinpath(@__DIR__, "results", run_name)  # Where to save this simulation
                                            # Create folder with same name as run name
paraview        = true                      # Whether to visualize with Paraview

# ------------ ENGINE POWER PARAMETERS ---------------------------------------------------

# Engine power 
shaft_power_hp          = 156.0                     # (hp) Shaft power at propeller shaft
shaft_power             = shaft_power_hp*745.699872 # (W) Shaft power at propeller shaft

# NOTE: Shaft power is the power delivered to the propeller shaft by the engine. It's
#       determined by the engine's performance characteristics and is typically specified
#       in the engine's technical documentation.

power_model_factor      = 0.9243                    # Calibration from previous runs

desired_power           = shaft_power / power_model_factor

pitch_step              = 0.1                       # (deg) Pitch step
allowed_power_error     = 0.75                      # (%) Maximum allowed error

# NOTE: The power model factor is a calibration factor that was determined from previous
#       runs of this propeller in climb regime. It is used to adjust the target shaft
#       power.
#       It's needed because auxiliary simulation of the propeller pitch is done using a
#       simplified model that does not account for all the aerodynamic effects that are
#       present in the full simulation.
#       The factor was determined by comparing the calculated shaft power from the
#       simplified model to the actual shaft power of the propeller at the desired
#       operating conditions.
#       The factor is then used to adjust the target shaft power for the pitch
#       calculation, ensuring that the final pitch value is accurate and representative
#       of the actual propeller performance.

# ------------ GEOMETRY PARAMETERS -------------------------------------------------------

# Rotor geometry
rotor_file      = "clarky_3blade_180cm.csv"         # Rotor geometry file (main)
data_path       = joinpath(@__DIR__,                # Directory of the script
                  "clarky_database")                # Path to rotor & airfoil database

#pitch          = 00.00                             # (deg) Pitch at 0.75R

CW              = false                             # Clock-wise rotation viewed from the
                                                    # front --> RH prop turns CCW
xfoil           = true                              # Whether to run XFOIL
ncrit           = 9                                 # Turbulence criterion for XFOIL

# NOTE: If 'xfoil=true', command XFOIL will be run to generate airfoil polars for each
#       blade element before starting the actual simulation. XFOIL is run on the airfoil
#       contours found in 'clarky_3blade_180cm_airfoils.csv' that leads to specific
#       airfoils in folder 'airfoils'. XFOIL is run at the corresponding local Reynolds
#       numbers using Ma=0 polars along the blade and it generates polars for each blade
#       airfoil. Compressibility is subsequently corrected during the simulation using
#       the local Mach number and 'sound_spd'.
#       Alternatively, pre-computed airfoil polars can be provided in folder 'airfoils'
#       and pointed at through rotor file 'rotor_file'.

# Discretization
n               = 50                        # Number of blade elements per blade
r               = 1/10                      # Geometric expansion of blade elements

# NOTE: A geometric expansion of 10 means that the spacing between blade elements at the
#       tip is 1/10 of the spacing between blade elements at the hub. Refining the
#       discretization towards the blade tip is done in order to better resolve the tip
#       vortex.

# Read radius of this rotor and number of blades
R, B            = uns.read_rotor(rotor_file; data_path=data_path)[[1,3]]

# ------------ ATMOSPHERIC PARAMETERS ----------------------------------------------------

# International Standard Atmosphere at Sea Level (ISA/SL)
T0              = 288.15                    # (K) temperature
p0              = 101325.00                 # (Pa) pressure
Rair            = 287.05287                 # (J/(kg*K)) Gas constant for air
g0              = 9.80665                   # (m/s^2) Earth's gravitational constant
L               = 0.0065                    # (K/m) Standard atmospheric lapse rate
kappa           = 1.4                       # adiabatic coefficient

# Pressure altitude
pressure_alt_ft = 1000.00                           # (ft) Pressure altitude
h               = pressure_alt_ft * 0.3048          # (m) Altitude in meters

# Temperature
outside_air_temp= :standard                         # (°C) Outside air temperature   

if  outside_air_temp===:standard
    temperature = T0 - L*h                          # (K) Temperature at altitude
else
    temperature = outside_air_temp + 273.15         # (K) Outside air temperature
end   

# Ideal gas law
if  pressure_alt_ft     == 0
    pressure            = p0                        # (Pa) SL pressure
else
    pressure            = p0*(1-2.256e-5*h)^5.256   # (Pa) Pressure at altitude
end

rho             = pressure / (Rair*temperature)     # (kg/m^3) Density at altitude

# Speed of sound
speedofsound    = sqrt(kappa*Rair*temperature)      # (m/s) Speed of sound at altitude

# Sutherland's law
mu              = 1.458e-6 *                        # (Pa*s) Dynamic air viscosity
                (temperature^(3/2) / 
                (temperature + 110.4))

# ------------ Print atmospheric parameters ----------------------------------------------

print_header("ATMOSPHERIC PARAMETERS")              

print_item("Pressure altitude", @sprintf("%.0f ft", pressure_alt_ft))
print_item("Temperature",       @sprintf("%.2f K", temperature))
println()

print_item("Pressure",          @sprintf("%.2f Pa", pressure))
print_item("Air density",       @sprintf("%.6f kg/m³", rho))
println()

print_item("Speed of sound",    @sprintf("%.4f m/s", speedofsound))
println()

print_item("Dynamic viscosity", @sprintf("%.6e Pa·s", mu))

# ------------ SIMULATION PARAMETERS -----------------------------------------------------

# Operating conditions
RPM             = 2400.0                    # RPM

IAS             = 75.0                      # (KTS) Indicated airspeed

TAS             = IAS * sqrt(1.225/rho)     # (KTS) True airspeed
V_x             = TAS*1.852/3.6             # (m/s) True airspeed in m/s

z_angle         = 5.0                       # (deg) AOA - wing incidence angle (alpha T)
y_angle         = - 0.0                     # (deg) side installation angle (beta T)

# NOTE: Side installation angle helps counter RH propeller turning moment. Both AOA and
#       side installation angle are taken as average values known for many different
#       SEP aircraft, and are not from any specific AFM nor experimentally confirmed

magVinf         = V_x / (cosd(z_angle)*     # (m/s) Freestream velocity
                cosd(y_angle))

V_y             = magVinf*cosd(z_angle)*sind(y_angle)
V_z             = magVinf*sind(z_angle)

Vinf(X, t)      = [V_x, V_y, V_z]                   # Freestream velocity vector

J               = V_x / ((RPM/60) * 2*R)            # (Vinf/n*D) Advance ratio

ReD             = 2*pi*RPM/60*R * rho/mu * 2*R      # Diameter-based Reynolds number

Matip           = 2*pi*RPM/60*R / speedofsound      # Blade tip Mach number

velocity = Vinf(zeros(3), 0)

# ------------ Print simulation parameters -----------------------------------------------

print_header("SIMULATION PARAMETERS")

print_item("RPM",           @sprintf("%.0f", RPM))
println()

print_item("IAS",           @sprintf("%.2f kt", IAS))
print_item("TAS",           @sprintf("%.2f kt", TAS))
println()

print_item("Alpha T",       @sprintf("%.1f°", z_angle))
print_item("Beta T",        @sprintf("%.1f°", y_angle))
println()

print_item("V∞",            @sprintf(   "[%.3f, %.3f, %.3f] m/s",
                                        velocity[1], velocity[2], velocity[3]))
println()

print_item("Advance ratio", @sprintf("%.6f", J))
println()

print_item("Tip Mach",      @sprintf("%.4f", Matip))
print_item("Tip Re",        @sprintf("%.4e", ReD))

# ------------ SOLVER PARAMETERS ---------------------------------------------------------

# Aerodynamic solver
VehicleType     = uns.UVLMVehicle                   # Unsteady solver
const_solution  = VehicleType==uns.QVLMVehicle      # Whether to assume that the solution
                                                    # is constant or not
# Time parameters
nrevs           = 10                                # Number of revolutions in simulation
nsteps_per_rev  = 108                               # Time steps per revolution

nsteps          = const_solution ? 2 : nrevs*nsteps_per_rev     # Number of time steps
ttot            = nsteps/nsteps_per_rev / (RPM/60)              # (s) total sim time

# VPM particle shedding
p_per_step      = 2                                 # Sheds per time step
shed_starting   = true                              # Whether to shed starting vortex
shed_unsteady   = true                              # Whether to shed vorticity from
                                                    # unsteady loading

max_particles   = ((2*n+1)*B)*nsteps*p_per_step + 1             # Max number of particles

#Regularization
sigma_rotor_surf= R/40                      # Rotor-on-VPM smoothing radius
lambda_vpm      = 2.125                     # VPM core overlap VPM smoothing radius

sigma_vpm_overwrite     = lambda_vpm * 2*pi*R / (nsteps_per_rev*p_per_step)

# Rotor solver
vlm_rlx         = 0.7                               # VLM relaxation
hubtiploss_correction   =   ((1.0, 1.0, 1.0, 1.0),  # Prandtl correction forces lift
                            (1.2, 1.0, 1.0, 1.0))   # near hub and tip to value zero

# VPM solver
vpm_viscous     = vpm.Inviscid()                    # VPM viscous diffusion scheme

# NOTE: In most practical situations, propellers operate at a Reynolds number high enough
#       that viscous diffusion in the wake is negligible.
#       For practical reasons, it doesn't make much of a difference whether simulation is
#       run with viscous diffusion enabled or disabled.

# ------------ 1) AUXILIARY SIMULATION ---------------------------------------------------

function propeller_power(auxiliary_pitch)

    # Generate rotor with auxiliary pitch
    auxiliary_rotor = uns.generate_rotor(rotor_file;    pitch=auxiliary_pitch,
                                                        n=n, CW=CW, blade_r=r,
                                                        altReD=[RPM, J, mu/rho],
                                                        xfoil=xfoil,
                                                        ncrit=ncrit,
                                                        data_path=data_path,
                                                        verbose=false,
                                                        verbose_xfoil=false,
                                                        plot_disc=false
                                                        );

    vlm.solvefromCCBlade(   auxiliary_rotor, Vinf, RPM, rho;
                            sound_spd=speedofsound,
                            hubtiploss_correction=hubtiploss_correction,
                            verbosewarn=false
                            );

    # Calculate thrust and torque coefficients
    CT, CQ = vlm.calc_thrust_torque_coeffs(auxiliary_rotor, rho)

    return 2*pi*CQ*rho*(RPM/60)^3*(2*R)^5

end

# ------------ 2) PITCH CALCULATION ------------------------------------------------------

# Find power-matched pitch using bisection
pitch_low, pitch_high = 10.5, 30.0                  # lowest and highest pitch for
                                                    # representative propeller

auxiliary_simulation_runtime = @elapsed begin       # Time the auxiliary simulation

    for iteration in 1:8                            # Number of iterations for bisection
        global pitch_low, pitch_high

        auxiliary_pitch = (pitch_low + pitch_high)/2
        auxiliary_power = propeller_power(auxiliary_pitch)

        if auxiliary_power < desired_power
            pitch_low = auxiliary_pitch
        else
            pitch_high = auxiliary_pitch
        end
    end

end

# NOTE: This for function loops until it finds the pitch that matches the desired shaft
#       power. It does this by calculating the power at a given pitch and comparing it to
#       the desired power.
#       If the calculated power is less than the desired power, it increases the pitch,
#       otherwise it decreases the pitch.
#       This process is repeated until the pitch that matches the desired power is found
#       within a certain tolerance.

pitch_calculated        = (pitch_low + pitch_high)/2            # (deg) Calculated pitch
                                                                # for desired shaft power
pitch                   = floor(pitch_calculated/pitch_step)*   # (deg) true pitch at
                        pitch_step                              # 0.75 R rounded to 0.1
                                                                # (lower value)

# ------------ Print pitch calculation results -------------------------------------------

print_header("PITCH CALCULATION (power matching)")
                                            
print_item("Maximum shaft power", @sprintf("%.1f hp", shaft_power_hp))
print_item("Calculated pitch",    @sprintf("%.1f° at 0.75R", pitch))
println()

# ------------ 3) VEHICLE DEFINITION -----------------------------------------------------

println("Generating geometry...")

rotor_generation_runtime = @elapsed begin           # Time the rotor & XFOIL generation

    # Generate rotor
    rotor           = uns.generate_rotor(rotor_file;    pitch=pitch,
                                                    n=n, CW=CW, blade_r=r,
                                                    altReD=[RPM, J, mu/rho],
                                                    xfoil=xfoil,
                                                    ncrit=ncrit,
                                                    data_path=data_path,
                                                    verbose=true,
                                                    verbose_xfoil=false,
                                                    plot_disc=true
                                                    );

end

println("Generating vehicle...")

# Generate vehicle
system          = vlm.WingSystem()          # System of all FLOWVLM objects
vlm.addwing(system, "Rotor", rotor)

rotors          = [rotor];                  # Defining this rotor as its own system
rotor_systems   = (rotors, );               # All systems of rotors

wake_system     = vlm.WingSystem()          # System that will shed a VPM wake

vlm.addwing(wake_system, "Rotor", rotor)

vehicle         = VehicleType(  system;
                                rotor_systems=rotor_systems,
                                wake_system=wake_system
                                );

# NOTE: Through the 'rotor_systems' keyword argument to 'uns.VLMVehicle', any systems
#       (groups) of rotors that share a common RPM are declared. Later, declared control
#       inputs to each rotor system will define the 'uns.KinematicManeuver'.

# ------------ 4) MANEUVER DEFINITION ----------------------------------------------------

# Non-dimensional translational velocity of vehicle over time
Vvehicle(t)     = zeros(3)

# Angle of the vehicle over time
anglevehicle(t) = zeros(3)

# RPM control input over time (RPM over 'RPMref')
RPMcontrol(t)   = 1.0

angles          = ()                        # Angle of each tilting system (none)
RPMs            = (RPMcontrol, )            # RPM of each rotor system

maneuver        = uns.KinematicManeuver(angles, RPMs, Vvehicle, anglevehicle)

# NOTE: 'FLOWUnsteady.KinematicManeuver' defines a maneuver with prescribed kinematics.
#       'Vvehicle' defines the velocity of the vehicle (vector) over time.
#       'anglevehicle' defines the attitude of the vehicle over time.
#       'angle' defines the tilting angle of each system over time.
#       'RPM' defines the RPM of each rotor system over time.
#
#       Each of these functions receives a nondimensional time 't', which is the
#       simulation time by the total time 'ttot', from 0 to 1, beginning to the end
#       of simulation. They all return a nondimensional output that is then scaled by
#       either a reference velocity ('Vref') or a reference RPM ('RPMref').
#
#       Defining the kinematics and controls of the maneuver in this way allows the user
#       to have more control over how fast to perform the maneuver, since total time,
#       reference velocity and RPM are then defined in the simulation definitions.

# ------------ 5) SIMULATION DEFINITION --------------------------------------------------

Vref            = 0.0                       # Reference velocity to scale maneuver by
RPMref          = RPM                       # Reference RPM to scale maneuver by

Vinit           = Vref*Vvehicle(0)          # Initial vehicle velocity
Winit           = pi/180*                   # Initial angular velocity
                (anglevehicle(1e-6) -
                anglevehicle(0)) /
                (1e-6*ttot)

simulation      = uns.Simulation(vehicle, maneuver, Vref, RPMref, ttot;
                Vinit=Vinit, Winit=Winit);

# ------------ 6) MONITORS DEFINITIONS ---------------------------------------------------

figs, figaxs    = [], []                    # Figures generated by monitor

# Generate rotor monitor
monitor_rotor   = 
    uns.generate_monitor_rotors(    rotors, J, rho, RPM, nsteps;
                                    t_scale=RPM/60,             # Scaling factor for time
                                    t_lbl="Revolutions",        # Label for time axis
                                    out_figs=figs,
                                    out_figaxs=figaxs,
                                    save_path=save_path,
                                    run_name=run_name,
                                    figname="rotor monitor",
                                    );

# Store sectional results
Np_history      = fill(NaN, nsteps, B, rotor.m)     # (N/m) Normal load history
Tp_history      = fill(NaN, nsteps, B, rotor.m)     # (N/m) Tangential load history
Gamma_history   = fill(NaN, nsteps, B, rotor.m)     # (m^2/s) Circulation history

function monitor_sectional(sim, PFIELD, T, DT; optargs...)      # Monitor function to
                                                                # store sectional results
    if 1 <= PFIELD.nt <= nsteps                     
        step = PFIELD.nt

        for bi in 1:B
            Np_history[step, bi, :] .=                          
                rotor.sol["Np"]["field_data"][bi]               

            Tp_history[step, bi, :] .=
                rotor.sol["Tp"]["field_data"][bi]

            Gamma_history[step, bi, :] .=
                vlm.get_blade(rotor, bi).sol["Gamma"]
        end
    end
    return false

end

monitor_all = uns.concatenate(monitor_rotor, monitor_sectional) # Monitor function to
                                                                # store all monitor data

# ------------ 7) RUN SIMULATION --------------------------------------------------------

println("Running simulation...")

uns.run_simulation( simulation, nsteps;
                    # ---- ATMOSPHERIC PARAMETERS --------------------
                    rho=rho, mu=mu, sound_spd=speedofsound,
                    # ---- SIMULATION PARAMETERS ---------------------
                    Vinf=Vinf,
                    # ---- SOLVER PARAMETERS -------------------------
                    p_per_step=p_per_step,
                    max_particles=max_particles,
                    vpm_viscous=vpm_viscous,
                    sigma_vlm_surf=sigma_rotor_surf,
                    sigma_rotor_surf=sigma_rotor_surf,
                    sigma_vpm_overwrite=sigma_vpm_overwrite,
                    vlm_rlx=vlm_rlx,
                    hubtiploss_correction=hubtiploss_correction,
                    shed_unsteady=shed_unsteady,
                    shed_starting=shed_starting,
                    extra_runtime_function=monitor_all,
                    debug=true,
                    # ---- POSTPROCESSING ----------------------------
                    save_path=save_path,
                    run_name=run_name 
                    );

last_step_range = nsteps-nsteps_per_rev+1:nsteps                # Define last step

# ------------ 8) PERFORMANCE CALCULATION ------------------------------------------------

# Define path to save sectional history file
sectional_file  = joinpath( save_path,                          # Path to sectional
                            run_name*"_sectional_history.csv"   # history file
                            );

open(sectional_file, "w") do io

    println(
                io,
                "step,revolution,blade,element,r_R,"*
                "Np_N_per_m,Tp_N_per_m,Gamma_m2_per_s"
                );

    for step in last_step_range
        revolution = step/nsteps_per_rev

        for blade in 1:B
            for element in 1:rotor.m

                println(
                            io,
                            "$(step),$(revolution),$(blade),$(element),"*
                            "$(rotor._r[element]/rotor.rotorR),"*
                            "$(Np_history[step, blade, element]),"*
                            "$(Tp_history[step, blade, element]),"*
                            "$(Gamma_history[step, blade, element])"
                            );

            end
        end
    end

end

sectional = readdlm(    sectional_file,
                        ',', Float64; skipstart=1
                        );

rows_per_rev = nsteps_per_rev * B * rotor.m

last_rev_sectional  = @view sectional[
                    end-rows_per_rev+1:end, :
                    ]

# ------------ Blade loading and circulation calc (last revolution, all blades avg) ------

Np_mean =   [
    mean(@view last_rev_sectional[element:rotor.m:end, 6])
        for element in 1:rotor.m
]

Tp_mean =   [
    mean(@view last_rev_sectional[element:rotor.m:end, 7])
        for element in 1:rotor.m
]

Gamma_mean =    [
    mean(@view last_rev_sectional[element:rotor.m:end, 8])
        for element in 1:rotor.m
]

r_over_R = rotor._r ./ rotor.rotorR

# Save convergence data for the entire simulation
convergence = readdlm(                                          # Convergence data monitor
    joinpath(save_path, run_name*"_convergence.csv"),           # Path to convergence data 
    ',', Float64; skipstart=1                                   # Skip header row
);

last_revolution = @view convergence[    end-nsteps_per_rev +    # Selection of last
                                        1:end, :]               # revolution rows

# ------------ Performance calc (last revolution avg) ------------------------------------

CT              = mean(@view last_revolution[:, 5])     # Mean thrust coeff over last rev
CQ              = mean(@view last_revolution[:, 6])     # Mean torque coeff over last rev

n_rev_s         = RPM/60                            # (rev/s) Number of revs per second
diameter        = 2*R                               # (m) Propeller diameter

CP              = 2*pi*CQ                           # Mean power coefficient

thrust          = CT*rho*n_rev_s^2*diameter^4       # (N) Total thrust
torque          = CQ*rho*n_rev_s^2*diameter^5       # (N*m) Total torque

calculated_shaft_power  = 2*pi*n_rev_s*torque       # (W) Calculated shaft power
effective_power         = thrust*V_x                # (W) Effective power
propulsive_efficiency   = effective_power/          # Propulsive efficiency
                        calculated_shaft_power

power_error     = 100*(calculated_shaft_power       # (%) Shaft-power error
                - shaft_power)/shaft_power

# ------------ Print power matching results ----------------------------------------------

power_status = if power_error > 0.0
    "REJECTED - exceeds maximum engine power"
elseif power_error < -allowed_power_error
    "REJECTED - more than $(allowed_power_error)% below maximum"
else
    "ACCEPTED - within permitted power range"

end

# ------------ 9) PERFORMANCE RESULTS ----------------------------------------------------

# ------------ Print blade loading results (last revolution, all blades avg) -------------

print_header("BLADE SECTION RESULTS (last revolution, all blades average)")

@printf("  %7s %9s %14s %14s %16s\n",
        "Element", "r/R", "Np (N/m)", "Tp (N/m)", "Gamma (m²/s)")

println(repeat("─", PRINT_WIDTH))

for i in eachindex(r_over_R)
    @printf("  %7d %9.4f %14.2f %14.2f %16.4f\n",
            i, r_over_R[i], Np_mean[i], Tp_mean[i], Gamma_mean[i])
end

#println()
#print_item("Sectional-history file", sectional_file)

#println("\n    Sectional-history file: $(sectional_file)")

# ------------ Print performance results (last revolution average) -----------------------

print_header("PERFORMANCE RESULTS (last revolution average)")

print_item("Pitch at 0.75R",        @sprintf("%.1f°", pitch))
println()

print_item("Thrust coefficient CT", @sprintf("%.6f", CT))
print_item("Torque coefficient CQ", @sprintf("%.6f", CQ))
print_item("Power coefficient CP",  @sprintf("%.6f", CP))
println()

print_item("Thrust", @sprintf("%.2f N", thrust))
print_item("Torque", @sprintf("%.2f N·m", torque))
println()

print_item( "Maximum shaft power",
            @sprintf("%.3f kW  (%.1f hp)",
                    shaft_power / 1000,
                    shaft_power / 745.699872))

print_item( "Calculated shaft power",
            @sprintf("%.3f kW  (%.1f hp)",
                    calculated_shaft_power / 1000,
                    calculated_shaft_power / 745.699872))
println()

print_item( "Effective power",
            @sprintf("%.3f kW", effective_power / 1000))
println()

print_item( "Propulsive efficiency",
            @sprintf("%.2f %%", 100 * propulsive_efficiency))
println()

print_item( "Shaft-power error",
           @sprintf("%+.2f %%", power_error))

print_item( "Power-limit status", power_status)

# ------------ 10) POSTPROCESSING ---------------------------------------------------------

# Post-process monitor plots
#include(joinpath(uns.examples_path, "propeller", "propeller_postprocessing.jl"))

# Save monitor plots
figs[1].savefig(joinpath(save_path, run_name*   "-simmonitor.png"),
                                                dpi = 600, transparent = false)

# ------------ Runtime summary -----------------------------------------------------------

total_script_runtime = (time_ns() - script_start_time)/1e9      # Total script runtime

print_header("RUNTIME SUMMARY")

print_item( "Auxiliary pitch simulation",
            format_runtime(auxiliary_simulation_runtime))

print_item( "Main rotor generation",
            format_runtime(rotor_generation_runtime))

print_item( "Total script runtime",
            format_runtime(total_script_runtime))

println(repeat("═", PRINT_WIDTH))
println()

# ------------ 11) VISUALIZATION ----------------------------------------------------------

if paraview
    println("Calling ParaView...")

    #Files to open in ParaView
    files = joinpath(save_path, run_name*"_pfield...xmf;")
    for bi in 1:B
        global files 
        files *= run_name*"_Rotor_Blade$(bi)_loft...vtk;"
        files *= run_name*"_Rotor_Blade$(bi)_vlm...vtk;"
    end

    # Call ParaView
    run(`paraview.exe --data=$(files)`)

end

# ------------ ADVANCE RATIO SWEEP -------------------------------------------------------

# include(joinpath(uns.examples_path, "propeller", "propeller_jsweep.jl"))

# NOTE: Advance ratio sweep is disabled for final versions of climb/cruise regime
#       simulations