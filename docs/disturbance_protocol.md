# Scientific Disturbance Parameter Verification Protocol

## 1. PV (Solar Photovoltaic)
* **Mathematical Model:** $P_{PV}(t) = \rho \cdot P_{PV,ref}(t)$
* **Input Parameters:** Penetration level $\rho \in \{0.25, 0.50, 1.00\}$.
* **SOURCE:** Real UK PV generation profile. The UK Power Networks Photovoltaic (PV) Solar Panel Energy Generation dataset (London Datastore) provides domestic PV active power measurements.
* **EXPERIMENTAL DESIGN:** The $\rho$ severity scaling is a controlled experimental design choice representing the installed peak relative to a reference capacity, not an inherent property of the raw dataset.
* **Expected Effect on Aggregate Signal:** $P_{net} = P_{load} - P_{PV}$. 
* **Metering Convention:** We assume a bidirectional/net export meter. Negative net load values represent net export to the grid and are explicitly permitted without clipping.

## 2. EV (Electric Vehicle)
* **Mathematical Model:** Constant Power (CC) draw during the charging session.
* **SOURCE:** UK Power Networks Low Carbon London EV Load Profiles. This dataset provides empirically derived arrival time distributions, session durations, and session energy constraints.
* **EXPERIMENTAL DESIGN:** 
  * Charging power: 3.3 kW, 7.4 kW, 7.4 kW $\times$ 2 sessions. These are controlled charging-power scenarios supported by domestic charging literature. If exact levels are absent from the dataset, they are enforced as experimental severity conditions.

## 3. Voltage Deviation
* **Phenomenon Selected:** Transient Voltage Dip. 
* **SOURCE-SUPPORTED PHENOMENON:** A voltage dip is a reduction of RMS voltage below the relevant dip threshold (0.90 pu). BS EN 50160 provides the power-quality framework within which voltage dips are characterized.
* **EXPERIMENTAL DESIGN:** 
  * Nominal voltage $V_0 = 230$ V.
  * During the controlled event: $V(t)/V_0 \in \{0.85, 0.70, 0.50\}$.
  * Event duration: 1 minute.
  * *Distinction:* These are CONTROLLED EXPERIMENTAL SEVERITY LEVELS selected to span mild, moderate, and severe voltage-deviation conditions. An event duration of 1 minute is adopted as a controlled experimental design choice, while EN 50160 provides the framework. They are NOT claimed to be levels mandated by EN 50160.

## 4. ZIP Model
* **Mathematical Model:** $P'_a(t) = P_a(t) \cdot \left[ \alpha_Z \left(\frac{V(t)}{V_0}\right)^2 + \alpha_I \left(\frac{V(t)}{V_0}\right) + \alpha_P \right]$
* **Fridge Coefficients:** $\alpha_Z = 1.19, \alpha_I = -0.26, \alpha_P = 0.07$. 
  * *SOURCE-VERIFIED:* These are literature-derived appliance load-model parameters for refrigerators (Chassin et al., 2008). They are explicitly model parameters, not measured coefficients from UK-DALE.
* **Kettle Coefficients:** $\alpha_Z = 1, \alpha_I = 0, \alpha_P = 0$. 
  * *EXPERIMENTAL DESIGN:* Idealized resistive load assumption.

## 5. Disturbance Realisations
* 10 controlled disturbance realisations per severity condition.
* **Tracking:** Every realisation records: `experiment_id`, `disturbance_realisation`, `random_seed`, `severity_index`. These are not independent statistical observations but controlled factorial placements.
