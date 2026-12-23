import matplotlib
matplotlib.use("Agg")
from IPython.display import display
import pandas as pd
import numpy as np
#Define the simulation parameters

rng = np.random.default_rng(42)

n_crystals = 500

k_B = 3.07
k_Al = 0.38
k_Ga = 0.38
k_P = 0.38

C_min = 1e9
C_max = 3e11

yield_limit = 2e11

g = np.linspace(0, 0.99, 1000)

sample_positions = np.array([0.02, 0.25, 0.45, 0.99])

print("Number of crystals:", n_crystals)
print("Number of positions:", len(g))
print("Sample positions:", sample_positions)
print("Yield limit:", yield_limit)

# Generate initial impurity concentrations to simulate 500 crystals with different melt compositions.

C0_B = np.exp(rng.uniform(np.log(C_min), np.log(C_max), n_crystals))
C0_Al = np.exp(rng.uniform(np.log(C_min), np.log(C_max), n_crystals))
C0_Ga = np.exp(rng.uniform(np.log(C_min), np.log(C_max), n_crystals))
C0_P = np.exp(rng.uniform(np.log(C_min), np.log(C_max), n_crystals))

crystals = pd.DataFrame({
    "Boron": C0_B,
    "Aluminium": C0_Al,
    "Gallium": C0_Ga,
    "Phosphorus": C0_P
})

print("Crystal dataset shape:", crystals.shape)
display(crystals.head())
# Calculate how each impurity concentration changes during crystal growth.
def scheil(C0, k, g):
    return k * C0 * (1 - g) ** (k - 1)

C_B = scheil(C0_B[:, None], k_B, g)
C_Al = scheil(C0_Al[:, None], k_Al, g)
C_Ga = scheil(C0_Ga[:, None], k_Ga, g)
C_P = scheil(C0_P[:, None], k_P, g)

print("Boron shape:", C_B.shape)
print("Aluminium shape:", C_Al.shape)
print("Gallium shape:", C_Ga.shape)
print("Phosphorus shape:", C_P.shape)
# Calculate net impurity to determine the usable regions of each crystal.
N_net = C_B + C_Al + C_Ga - C_P

print("Net impurity shape:", N_net.shape)
print("Minimum net impurity:", N_net.min())
print("Maximum net impurity:", N_net.max())

print("First five values of the first crystal:")
print(N_net[0, :5])

# Calculate the true yield to determine the usable fraction of each simulated crystal.
true_yield = np.mean(np.abs(N_net) <= yield_limit, axis=1)

crystals["True Yield"] = true_yield

print("True yield shape:", true_yield.shape)
print("Minimum yield:", true_yield.min())
print("Maximum yield:", true_yield.max())
print("Average yield:", round(true_yield.mean(), 4))

display(crystals.head())
# Visualize net impurity to understand which regions of the crystal satisfy the yield limit.
import matplotlib.pyplot as plt

plt.figure(figsize=(10, 5))

plt.plot(g, N_net[0], color="blue", label="Net Impurity")

plt.axhline(y=yield_limit, color="red", linestyle="--",
            label="Upper Limit")

plt.axhline(y=-yield_limit, color="red", linestyle="--",
            label="Lower Limit")

plt.axhspan(-yield_limit, yield_limit, color="green",
            alpha=0.15, label="Acceptable Region")

plt.xlabel("Fraction Solidified (g)")
plt.ylabel("Net Impurity (cm⁻³)")
plt.title("Net Impurity Profile of Crystal 0")
plt.legend()
plt.grid(alpha=0.3)
plt.show()
# Calculate net impurity at four measurement positions to simulate limited crystal measurements.
B_sample = scheil(C0_B[:, None], k_B, sample_positions)
Al_sample = scheil(C0_Al[:, None], k_Al, sample_positions)
Ga_sample = scheil(C0_Ga[:, None], k_Ga, sample_positions)
P_sample = scheil(C0_P[:, None], k_P, sample_positions)

N_sample = B_sample + Al_sample + Ga_sample - P_sample

print("Sample shape:", N_sample.shape)
print("Sample positions:", sample_positions)
print("First crystal measurements:")
print(N_sample[0])
# Add log-normal noise to simulate uncertainty in real crystal measurements.
noise_sigma = np.sqrt(np.log(1 + 0.8**2))

noise = rng.lognormal(
    mean=-0.5 * noise_sigma**2,
    sigma=noise_sigma,
    size=N_sample.shape
)

N_noisy = N_sample * noise

print("Noisy sample shape:", N_noisy.shape)

print("Original measurements:")
print(N_sample[0])

print("Noise factors:")
print(noise[0])

print("Noisy measurements:")
print(N_noisy[0])
# Compare original and noisy measurements to understand how noise affects the crystal profile.
plt.figure(figsize=(10, 5))

plt.plot(g, N_net[0], color="blue", label="True Scheil Curve")

plt.scatter(sample_positions, N_sample[0],
            color="green", s=80, label="Original Measurements")

plt.scatter(sample_positions, N_noisy[0],
            color="red", marker="x", s=100, label="Noisy Measurements")

plt.axhline(y=yield_limit, color="black", linestyle="--",
            label="Yield Limits")

plt.axhline(y=-yield_limit, color="black", linestyle="--")

plt.axhspan(-yield_limit, yield_limit, color="green", alpha=0.1)

plt.xlabel("Fraction Solidified (g)")
plt.ylabel("Net Impurity (cm⁻³)")
plt.title("Original and Noisy Measurements of Crystal 0")
plt.legend()
plt.grid(alpha=0.3)
plt.show()
# Estimate crystal yield using straight lines between the four noisy measurements.
linear_profiles = []

for i in range(n_crystals):

    linear_values = np.interp(g, sample_positions, N_noisy[i])
    linear_profiles.append(linear_values)

linear_profiles = np.array(linear_profiles)

linear_yield = np.mean(np.abs(linear_profiles) <= yield_limit, axis=1)

crystals["Linear Yield"] = linear_yield

print("Linear profile shape:", linear_profiles.shape)
print("Average true yield:", round(true_yield.mean(), 4))
print("Average linear yield:", round(linear_yield.mean(), 4))

display(crystals[["True Yield", "Linear Yield"]].head())
# Compare the true and linear profiles to understand the estimation differences.
plt.figure(figsize=(10, 5))

plt.plot(g, N_net[0], color="blue", label="True Scheil Curve")

plt.plot(g, linear_profiles[0], color="orange",
         linestyle="--", label="Linear Interpolation")

plt.scatter(sample_positions, N_noisy[0],
            color="red", marker="x", s=100,
            label="Noisy Measurements")

plt.axhline(y=yield_limit, color="black", linestyle="--",
            label="Yield Limits")

plt.axhline(y=-yield_limit, color="black", linestyle="--")

plt.axhspan(-yield_limit, yield_limit, color="green", alpha=0.1)

plt.xlabel("Fraction Solidified (g)")
plt.ylabel("Net Impurity (cm⁻³)")
plt.title("True vs Linear Interpolation for Crystal 0")
plt.legend()
plt.grid(alpha=0.3)
plt.show()
# Calculate estimation errors to measure how accurately linear interpolation predicts yield.
from sklearn.metrics import mean_absolute_error, mean_squared_error

linear_mae = mean_absolute_error(true_yield, linear_yield)
linear_rmse = np.sqrt(mean_squared_error(true_yield, linear_yield))
linear_bias = np.mean(linear_yield - true_yield)

print("Linear Interpolation Results")
print("MAE:", round(linear_mae, 4))
print("RMSE:", round(linear_rmse, 4))
print("Bias:", round(linear_bias, 4))

# Reduce the numerical range of impurity values while preserving their signs for curve fitting.
def signed_log(x):
    return np.sign(x) * np.log1p(np.abs(x))

print("Original measurements:")
print(N_noisy[0])

print("Signed log measurements:")
print(signed_log(N_noisy[0]))
# Combine impurities with the same segregation coefficient to fit only two unknown parameters.
def scheil_model(g, B, combined):

    boron = scheil(B, k_B, g)
    other_impurities = scheil(combined, k_Al, g)

    return boron + other_impurities

combined_C0 = C0_Al + C0_Ga - C0_P

test_profile = scheil_model(g, C0_B[0], combined_C0[0])

print("Profile shape:", test_profile.shape)
print("Matches original profile:", np.allclose(test_profile, N_net[0]))
# Estimate the two unknown impurity parameters from noisy measurements using signed-log curve fitting.
from scipy.optimize import least_squares

def fit_scheil(measurements):

    def residuals(params):
        B, combined = params

        predicted = scheil_model(sample_positions, B * 1e11, combined * 1e11)

        return signed_log(predicted) - signed_log(measurements)

    initial_guess = [0.5, 0.1]

    result = least_squares(
        residuals,
        initial_guess,
        bounds=([0.01, -2.98], [3.0, 5.99])
    )

    return result.x * 1e11, result.success

fitted_params, success = fit_scheil(N_noisy[0])

print("Estimated Boron:", fitted_params[0])
print("Estimated Al + Ga - P:", fitted_params[1])
print("Fitting successful:", success)
# Calculate the fitted Scheil yield to compare it with the true and linear yields.
fitted_profile = scheil_model(g, fitted_params[0], fitted_params[1])

fitted_yield = np.mean(np.abs(fitted_profile) <= yield_limit)

print("True Yield:", round(true_yield[0], 4))
print("Linear Yield:", round(linear_yield[0], 4))
print("Scheil Yield:", round(fitted_yield, 4))
# Compare both estimation methods with the true profile to understand their prediction errors.
plt.figure(figsize=(10, 5))

plt.plot(g, N_net[0], color="blue",
         label="True Scheil Curve")

plt.plot(g, linear_profiles[0], color="orange",
         linestyle="--", label="Linear Interpolation")

plt.plot(g, fitted_profile, color="purple",
         linestyle="-.", label="Fitted Scheil Curve")

plt.scatter(sample_positions, N_noisy[0],
            color="red", marker="x", s=100,
            label="Noisy Measurements")

plt.axhline(y=yield_limit, color="black",
            linestyle="--", label="Yield Limits")

plt.axhline(y=-yield_limit, color="black", linestyle="--")

plt.axhspan(-yield_limit, yield_limit, color="green", alpha=0.1)

plt.xlabel("Fraction Solidified (g)")
plt.ylabel("Net Impurity (cm⁻³)")
plt.title("Comparison of Yield Estimation Methods for Crystal 0")
plt.legend()
plt.grid(alpha=0.3)
plt.show()
# Fit the Scheil curve to all 500 crystals to evaluate its overall yield estimation performance.
scheil_profiles = []
scheil_yield = []
fit_success = []

for i in range(n_crystals):

    params, success = fit_scheil(N_noisy[i])

    profile = scheil_model(g, params[0], params[1])

    estimated_yield = np.mean(np.abs(profile) <= yield_limit)

    scheil_profiles.append(profile)
    scheil_yield.append(estimated_yield)
    fit_success.append(success)

scheil_profiles = np.array(scheil_profiles)
scheil_yield = np.array(scheil_yield)
fit_success = np.array(fit_success)

crystals["Scheil Yield"] = scheil_yield

print("Scheil profile shape:", scheil_profiles.shape)
print("Successful fits:", fit_success.sum())
print("Failed fits:", (~fit_success).sum())

print("Average true yield:", round(true_yield.mean(), 4))
print("Average linear yield:", round(linear_yield.mean(), 4))
print("Average Scheil yield:", round(scheil_yield.mean(), 4))

display(crystals[["True Yield", "Linear Yield", "Scheil Yield"]].head())
# Compare estimation errors to determine which method predicts crystal yield more accurately.
scheil_mae = mean_absolute_error(true_yield, scheil_yield)
scheil_rmse = np.sqrt(mean_squared_error(true_yield, scheil_yield))
scheil_bias = np.mean(scheil_yield - true_yield)

yield_comparison = pd.DataFrame({
    "Method": ["Linear Interpolation", "Scheil Fitting"],
    "MAE": [linear_mae, scheil_mae],
    "RMSE": [linear_rmse, scheil_rmse],
    "Bias": [linear_bias, scheil_bias]
})

display(yield_comparison.round(4))
# Compare estimated and true yields visually to evaluate both methods across all 500 crystals.
plt.figure(figsize=(13, 5))

plt.subplot(1, 2, 1)

plt.scatter(true_yield, linear_yield, alpha=0.5, color="blue")
plt.plot([0, 1], [0, 1], "r--", label="Perfect Prediction")

plt.xlabel("True Yield")
plt.ylabel("Estimated Yield")
plt.title(f"Linear Interpolation\nMAE: {linear_mae:.4f}, RMSE: {linear_rmse:.4f}")
plt.xlim(-0.05, 1.05)
plt.ylim(-0.05, 1.05)
plt.legend()
plt.grid(alpha=0.3)

plt.subplot(1, 2, 2)

plt.scatter(true_yield, scheil_yield, alpha=0.5, color="green")
plt.plot([0, 1], [0, 1], "r--", label="Perfect Prediction")

plt.xlabel("True Yield")
plt.ylabel("Estimated Yield")
plt.title(f"Scheil Fitting\nMAE: {scheil_mae:.4f}, RMSE: {scheil_rmse:.4f}")
plt.xlim(-0.05, 1.05)
plt.ylim(-0.05, 1.05)
plt.legend()
plt.grid(alpha=0.3)

plt.tight_layout()
plt.show()

# Introduce position errors to simulate uncertainty in actual crystal measurement locations.
lower_positions = np.maximum(0, sample_positions - 0.1)
upper_positions = np.minimum(0.99, sample_positions + 0.1)

actual_positions = rng.uniform(
    lower_positions,
    upper_positions,
    size=(n_crystals, 4)
)

print("Actual positions shape:", actual_positions.shape)
print("Assumed positions:", sample_positions)
print("Actual positions of first crystal:", actual_positions[0])

print("Minimum position:", actual_positions.min())
print("Maximum position:", actual_positions.max())
# Calculate noisy impurity measurements at shifted positions to investigate the effect of location errors.
B_shifted = scheil(C0_B[:, None], k_B, actual_positions)
Al_shifted = scheil(C0_Al[:, None], k_Al, actual_positions)
Ga_shifted = scheil(C0_Ga[:, None], k_Ga, actual_positions)
P_shifted = scheil(C0_P[:, None], k_P, actual_positions)

N_shifted = B_shifted + Al_shifted + Ga_shifted - P_shifted

N_shifted_noisy = N_shifted * noise

print("Shifted measurement shape:", N_shifted_noisy.shape)

print("Original noisy measurements:")
print(N_noisy[0])

print("Shifted noisy measurements:")
print(N_shifted_noisy[0])
# Isolate the last slice while holding the other noisy measurements fixed.
x=N_noisy.copy()
x[:,-1]=N_shifted_noisy[:,-1]
print("Tail only MAE",np.mean(abs(np.array([np.mean(abs(np.interp(g,sample_positions,v))<=yield_limit) for v in x])-true_yield)))
import pandas as pd
import numpy as np
# Define parameters to generate simulated and realistic crystals with different Boron coefficients.
rng = np.random.default_rng(42)

n_simulated = 500
n_realistic = 80

k_B_simulated = 3.07
k_B_realistic = 2.5

k_Al = 0.38
k_Ga = 0.38
k_P = 0.38

C_min = 1e9
C_max = 3e11

yield_limit = 2e11

g = np.linspace(0, 0.99, 1000)

print("Simulated crystals:", n_simulated)
print("Realistic crystals:", n_realistic)
print("Simulated Boron coefficient:", k_B_simulated)
print("Realistic Boron coefficient:", k_B_realistic)
# Generate crystals with different Boron coefficients to compare simulated and realistic datasets.
def scheil(C0, k, g):
    return k * C0 * (1 - g) ** (k - 1)

def generate_crystals(n, k_B):

    C0_B = np.exp(rng.uniform(np.log(C_min), np.log(C_max), n))
    C0_Al = np.exp(rng.uniform(np.log(C_min), np.log(C_max), n))
    C0_Ga = np.exp(rng.uniform(np.log(C_min), np.log(C_max), n))
    C0_P = np.exp(rng.uniform(np.log(C_min), np.log(C_max), n))

    C_B = scheil(C0_B[:, None], k_B, g)
    C_Al = scheil(C0_Al[:, None], k_Al, g)
    C_Ga = scheil(C0_Ga[:, None], k_Ga, g)
    C_P = scheil(C0_P[:, None], k_P, g)

    N_net = C_B + C_Al + C_Ga - C_P

    true_yield = np.mean(np.abs(N_net) <= yield_limit, axis=1)

    net_melt = C0_B + C0_Al + C0_Ga - C0_P

    crystals = pd.DataFrame({
        "Net Melt Impurity": net_melt,
        "True Yield": true_yield
    })

    return crystals
# Generate the same 500 simulated crystals from Task 5 for neural network pretraining.
simulated_crystals = generate_crystals(n_simulated, k_B_simulated)

print("Simulated dataset shape:", simulated_crystals.shape)
print("Average true yield:", round(simulated_crystals["True Yield"].mean(), 4))

display(simulated_crystals.head())
# Generate 80 realistic crystals to evaluate how models perform under different growth conditions.
realistic_crystals = generate_crystals(n_realistic, k_B_realistic)

print("Realistic dataset shape:", realistic_crystals.shape)
print("Average true yield:", round(realistic_crystals["True Yield"].mean(), 4))

display(realistic_crystals.head())
# Split the realistic dataset to evaluate model performance on unseen crystals.
from sklearn.model_selection import train_test_split

X_real = realistic_crystals[["Net Melt Impurity"]]
y_real = realistic_crystals["True Yield"]

X_train, X_test, y_train, y_test = train_test_split(
    X_real, y_real,
    train_size=60,
    test_size=20,
    random_state=42
)

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)
print("Training labels:", y_train.shape)
print("Testing labels:", y_test.shape)
# Replace 80% of the input values with the training median to simulate default manufacturing records.
median_impurity = X_train["Net Melt Impurity"].median()

X_train_default = X_train.copy()
X_test_default = X_test.copy()

train_indices = X_train.sample(frac=0.8, random_state=42).index
test_indices = X_test.sample(frac=0.8, random_state=42).index

X_train_default.loc[train_indices, "Net Melt Impurity"] = median_impurity
X_test_default.loc[test_indices, "Net Melt Impurity"] = median_impurity

print("Median impurity:", median_impurity)
print("Training values replaced:", len(train_indices))
print("Testing values replaced:", len(test_indices))

display(X_train_default.head(10))
# Predict the median training yield to establish a baseline for comparing machine learning models.
from sklearn.metrics import mean_absolute_error, mean_squared_error

median_yield = y_train.median()

baseline_pred = np.full(len(y_test), median_yield)

baseline_mae = mean_absolute_error(y_test, baseline_pred)
baseline_rmse = np.sqrt(mean_squared_error(y_test, baseline_pred))
baseline_bias = np.mean(baseline_pred - y_test)

print("Median Baseline Results")
print("Median training yield:", round(median_yield, 4))
print("MAE:", round(baseline_mae, 4))
print("RMSE:", round(baseline_rmse, 4))
print("Bias:", round(baseline_bias, 4))
# Train a conventional machine learning model to predict yield using only realistic training data.
from sklearn.ensemble import RandomForestRegressor

rf_model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

rf_model.fit(X_train_default, y_train)

rf_pred = rf_model.predict(X_test_default)

rf_mae = mean_absolute_error(y_test, rf_pred)
rf_rmse = np.sqrt(mean_squared_error(y_test, rf_pred))
rf_bias = np.mean(rf_pred - y_test)

print("Random Forest Regression Results")
print("MAE:", round(rf_mae, 4))
print("RMSE:", round(rf_rmse, 4))
print("Bias:", round(rf_bias, 4))

# Standardize impurity values to help the neural network learn from large concentration values.
from sklearn.preprocessing import StandardScaler

X_simulated = simulated_crystals[["Net Melt Impurity"]]
y_simulated = simulated_crystals["True Yield"]

scaler = StandardScaler()

X_simulated_scaled = scaler.fit_transform(X_simulated)
X_train_scaled = scaler.transform(X_train_default)
X_test_scaled = scaler.transform(X_test_default)

print("Simulated training data:", X_simulated_scaled.shape)
print("Realistic training data:", X_train_scaled.shape)
print("Realistic testing data:", X_test_scaled.shape)
# Pretrain a neural network using simulated crystals to learn the relationship between melt impurity and yield.
from sklearn.neural_network import MLPRegressor

nn_model = MLPRegressor(
    hidden_layer_sizes=(32, 16),
    activation="relu",
    solver="adam",
    learning_rate_init=0.001,
    max_iter=2000,
    random_state=42,
    warm_start=True
)

nn_model.fit(X_simulated_scaled, y_simulated)

print("Neural network pretraining completed.")
print("Training iterations:", nn_model.n_iter_)
print("Final training loss:", round(nn_model.loss_, 6))
# Fine-tune the pretrained network to adapt its learned weights to realistic crystal data.
from copy import deepcopy

finetuned_model = deepcopy(nn_model)

finetuned_model.set_params(
    learning_rate_init=0.0001,
    max_iter=500,
    warm_start=True
)

finetuned_model.fit(X_train_scaled, y_train)

print("Fine-tuning completed.")
print("Training iterations:", finetuned_model.n_iter_)
print("Final training loss:", round(finetuned_model.loss_, 6))
# Check whether fine-tuning updated the pretrained neural network weights.
for i in range(len(nn_model.coefs_)):

    weight_change = np.linalg.norm(
        finetuned_model.coefs_[i] - nn_model.coefs_[i]
    )

    print("Layer", i + 1, "weight change:", round(weight_change, 8))
# Repeat fine-tuning with a longer stopping patience to allow further adaptation to realistic data.
finetuned_model_v2 = deepcopy(nn_model)

finetuned_model_v2.set_params(
    learning_rate_init=0.0001,
    max_iter=500,
    n_iter_no_change=50,
    tol=0.000001,
    warm_start=True
)

finetuned_model_v2.fit(X_train_scaled, y_train)

print("Second fine-tuning completed.")
print("Training iterations:", finetuned_model_v2.n_iter_)
print("Final training loss:", round(finetuned_model_v2.loss_, 6))
# Evaluate the fine-tuned neural network on unseen crystals to measure its prediction accuracy.
nn_pred = finetuned_model_v2.predict(X_test_scaled)

nn_pred = np.clip(nn_pred, 0, 1)

nn_mae = mean_absolute_error(y_test, nn_pred)
nn_rmse = np.sqrt(mean_squared_error(y_test, nn_pred))
nn_bias = np.mean(nn_pred - y_test)

print("Fine-tuned Neural Network Results")
print("MAE:", round(nn_mae, 4))
print("RMSE:", round(nn_rmse, 4))
print("Bias:", round(nn_bias, 4))

# Estimate physics-based yield from simulated crystals with similar net melt impurity values.
from sklearn.neighbors import KNeighborsRegressor

physics_model = KNeighborsRegressor(n_neighbors=20)

physics_model.fit(X_simulated, y_simulated)

physics_train_pred = physics_model.predict(X_train_default)
physics_test_pred = physics_model.predict(X_test_default)

print("Physics training predictions:", physics_train_pred.shape)
print("Physics testing predictions:", physics_test_pred.shape)

print("First five physics predictions:")
print(physics_train_pred[:5])
# Calculate prediction errors so the hybrid model can learn corrections to the physics-based estimates.
train_residuals = y_train - physics_train_pred

residual_comparison = pd.DataFrame({
    "True Yield": y_train,
    "Physics Prediction": physics_train_pred,
    "Residual": train_residuals
})

display(residual_comparison.head())

print("Average residual:", round(train_residuals.mean(), 4))
print("Minimum residual:", round(train_residuals.min(), 4))
print("Maximum residual:", round(train_residuals.max(), 4))
# Train a hybrid model to correct errors in the physics-based yield predictions.
X_hybrid_train = X_train_default.copy()
X_hybrid_test = X_test_default.copy()

X_hybrid_train["Physics Prediction"] = physics_train_pred
X_hybrid_test["Physics Prediction"] = physics_test_pred

hybrid_model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

hybrid_model.fit(X_hybrid_train, train_residuals)

predicted_residuals = hybrid_model.predict(X_hybrid_test)

hybrid_pred = physics_test_pred + predicted_residuals

hybrid_pred = np.clip(hybrid_pred, 0, 1)

print("Hybrid training data:", X_hybrid_train.shape)
print("Hybrid testing data:", X_hybrid_test.shape)

print("First five hybrid predictions:")
print(hybrid_pred[:5])
# Evaluate the hybrid model to determine whether learning residuals improves yield prediction.
hybrid_mae = mean_absolute_error(y_test, hybrid_pred)
hybrid_rmse = np.sqrt(mean_squared_error(y_test, hybrid_pred))
hybrid_bias = np.mean(hybrid_pred - y_test)

print("Hybrid Model Results")
print("MAE:", round(hybrid_mae, 4))
print("RMSE:", round(hybrid_rmse, 4))
print("Bias:", round(hybrid_bias, 4))
# Compare the original stopping rule with a reset of both training statistics.
m=deepcopy(nn_model)
print("Retained losses",m.best_loss_,finetuned_model_v2.best_loss_)
m.best_loss_=np.inf
m._no_improvement_count=0
m.set_params(learning_rate_init=.0001,max_iter=500,n_iter_no_change=50,tol=.000001)
m.fit(X_train_scaled,y_train)
print("Reset iterations and RMSE",m.n_iter_,np.sqrt(np.mean((np.clip(m.predict(X_test_scaled),0,1)-y_test)**2)))
print("Default prediction difference",np.max(abs(rf_pred[X_test_default.iloc[:,0]==median_impurity]-hybrid_pred[X_test_default.iloc[:,0]==median_impurity])))
