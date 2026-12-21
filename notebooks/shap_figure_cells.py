# Fig. 4 redraw: paste these cells into SurvBoost.ipynb AFTER final_model is trained
# and the new patient (X_patient) is defined. Uses: final_model, X_train_np,
# X_test_np, ALL_FEATURES, X_patient (same names as in your notebook).

# ---- Cell 1: corrected background (replaces shap.kmeans(X_train_np, 50)) ----
def shap_background(X, n=100, seed=42):
    rng = np.random.default_rng(seed)
    idx = list(rng.choice(len(X), min(n, len(X)), replace=False))
    for j in range(X.shape[1]):              # keep every category, e.g. M1
        for v in np.unique(X[:, j]):
            if not np.any(X[idx, j] == v):
                idx.append(int(np.flatnonzero(X[:, j] == v)[0]))
    return X[idx]

def predict_24m(X):
    X = np.atleast_2d(X).astype(np.float32)
    return np.array([fn(24.0) for fn in final_model.predict_survival_function(X)])

background = shap_background(X_train_np, 100)
explainer = shap.KernelExplainer(predict_24m, background)
base = float(np.ravel(explainer.expected_value)[0])

X_explain = X_test_np[:100]
shap_values = explainer.shap_values(X_explain, nsamples=500)

# ---- Cell 2: Fig. 4(a) global importance ----
shap.summary_plot(shap_values, X_explain, feature_names=ALL_FEATURES,
                  plot_type="bar", show=False)
plt.xlabel("mean(|SHAP value|) on P(T > 24 months)")
plt.tight_layout()
plt.savefig("fig4a_shap_global.png", dpi=300, bbox_inches="tight")
plt.show()

# ---- Cell 3: Fig. 4(b) patient waterfall ----
Xp = np.atleast_2d(np.asarray(X_patient, dtype=np.float32))
sv = np.asarray(explainer.shap_values(Xp, nsamples=500))[0]
p24 = predict_24m(Xp)[0]
print("base + sum(SHAP) =", round(base + sv.sum(), 4), " prediction =", round(p24, 4))

exp = shap.Explanation(values=sv, base_values=base, data=Xp[0],
                       feature_names=ALL_FEATURES)
shap.plots.waterfall(exp, max_display=len(ALL_FEATURES), show=False)
plt.title(f"P(T > 24 months) = {p24:.3f}")
plt.savefig("fig4b_shap_waterfall.png", dpi=300, bbox_inches="tight")
plt.show()
