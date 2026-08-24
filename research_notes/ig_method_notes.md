\# Integrated Gradients Method Notes



\## Baseline Selection



Baseline selection was performed using validation data only.



Three candidate baselines were considered:



\- normalized-zero baseline

\- black-image baseline

\- blurred-image baseline



\### Completeness comparison



At 100 integration steps:



\- Normalized zero mean relative error: 0.0083

\- Black image mean relative error: 0.0104

\- Blurred image mean relative error: 0.3216



The blurred baseline was excluded because of substantially poorer and less stable completeness.



\### Localization comparison



Normalized-zero and black-image baselines were compared on 10 positive validation images from 10 different patients using valid expert masks.



Black-image baseline:



\- Pointing Game accuracy: 0.90

\- Mean attribution mass inside mask: 0.2465

\- Median attribution mass inside mask: 0.1904



Normalized-zero baseline:



\- Pointing Game accuracy: 0.30

\- Mean attribution mass inside mask: 0.0586

\- Median attribution mass inside mask: 0.0454



\### Decision



The black-image baseline was selected for Integrated Gradients.



Although normalized zero had slightly lower completeness error, both had low completeness error, while the black-image baseline produced substantially better localization against expert masks.



All baseline selection was performed on validation data before final test-set XAI evaluation.

## Final Validation After IG Numerical Correction



The Integrated Gradients implementation was updated to use a right Riemann approximation with gradient evaluations at:



1/m, 2/m, ..., m/m



All important validation experiments were then repeated.



\### Integration Steps



Across 10 validation images:



\- 20 steps:

&#x20; - Mean completeness error: 0.1588

&#x20; - Median completeness error: 0.0674



\- 50 steps:

&#x20; - Mean completeness error: 0.0205

&#x20; - Median completeness error: 0.0204



\- 100 steps:

&#x20; - Mean completeness error: 0.0109

&#x20; - Median completeness error: 0.0061



Decision: 100 integration steps.



\### Baseline



At 100 steps:



\- Normalized zero:

&#x20; - Mean completeness error: 0.0070



\- Black image:

&#x20; - Mean completeness error: 0.0142



\- Blurred image:

&#x20; - Mean completeness error: 0.0682



Although normalized zero had slightly better completeness, localization on 10 validation patients strongly favored the black-image baseline:



\- Black image:

&#x20; - Pointing Game accuracy: 0.90

&#x20; - Mean attribution mass inside expert mask: 0.2554

&#x20; - Median attribution mass inside expert mask: 0.2012



\- Normalized zero:

&#x20; - Pointing Game accuracy: 0.10

&#x20; - Mean attribution mass inside expert mask: 0.0601

&#x20; - Median attribution mass inside expert mask: 0.0472



Decision: black-image baseline.



\### Sign Rule



Using the black-image baseline and 100 integration steps:



\- Positive-only:

&#x20; - Pointing Game accuracy: 0.90

&#x20; - Mean mass inside mask: 0.2554



\- Absolute:

&#x20; - Pointing Game accuracy: 0.90

&#x20; - Mean mass inside mask: 0.2467



\- Negative magnitude:

&#x20; - Pointing Game accuracy: 0.90

&#x20; - Mean mass inside mask: 0.2379



Decision: positive-only attribution.



\## Frozen IG Settings



\- Integration steps: 100

\- Baseline: true black image

\- Target class for positive localization: class 1

\- Channel aggregation: sum

\- Sign rule: positive-only

\- Normalization: divide by maximum to range 0 to 1

\- Localization threshold: not yet frozen, because it will be selected jointly for Grad-CAM and Integrated Gradients

