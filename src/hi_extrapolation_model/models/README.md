Encoder

Doit toujours accepter :

x: [B, T, F]

et retourner :

encoded: [B, T, D]
Backbone

Doit toujours accepter :

x: [B, T, D]
lengths: [B] | None
mask: [B, T] | None

et retourner :

features: [B, T, H]
Head

Doit toujours accepter :

features: [B, T, H]

et retourner :

preds: [B, T, O]