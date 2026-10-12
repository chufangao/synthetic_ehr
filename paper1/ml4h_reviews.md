Well controlled measurement of decoding granularity for synthetic EHR codes
Official Reviewby Reviewer 3oUN02 Oct 2026, 13:09 (modified: 05 Oct 2026, 22:22)Program Chairs, Area Chairs, Reviewers Submitted, Reviewer 3oUN, AuthorsRevisions
Summary:
The paper studies how many decoding steps a synthetic EHR generator needs to emit a visit's diagnosis codes. Codes emitted in the same step cannot condition on each other, so committing too many at once loses within-visit co-occurrence. Published generators sit at the extremes of one-shot medGAN and EHRDiffor one code per step HALO, SynTEG, and the space between has not been measured.

Relevance To Healthcare: 4: High
Presentation: 4: High
Significance: 3: Neutral
Soundness: 4: High
Strengths:
– The axis from one shot to one code per step decoding is well defined. A single any order checkpoint isolates step count as the only varying factor.

– The rate controlled φ-correlation metric, with a gain over null form, is well motivated. Rate preserving nulls score about 0.998 on per-code rates while destroying joint structure, which makes the case against standard metrics.

– These include an exact Ising ground truth self test, a negative control, axis-identity and density-match checks, and analysis choices fixed before fitting.

– Twenty clinically documented disease associations saturate at the same step count as the paper's own score. The HALO checkpoint sweep also reproduces the collapse on weights the authors did not train.

Weaknesses:
– It is fitted on four corpora, and 16 of the 28 bands come from MIMIC-III. Only an ordering of held out errors is claimed, and eICU is the only independent held out corpus.

– The exponent ranges from 0.32 to 0.69 across recovery thresholds, and from 0.07 to 0.59 across corpora. Sublinearity for every corpus holds only under the pre-specified specification.

– It applies to the 200 most frequent codes only. The budget roughly doubles at 500 codes, and rarer frequency bands need 5.5–14.6 steps. The tail is where synthetic EHR is most often used.

– The models are 11.7M parameters, much smaller than real generators. The co-occurrence score has not converged in cohort size, so comparisons are valid only within matched sizes.

– Utility is one mortality task on one corpus. Privacy instruments are at their floor and establish nothing. Fidelity is not examined by patient subgroup.

– The whole step range costs under a minute per 10,000 patients, and the efficiency gain is shown only on the HALO checkpoint, with one generation seed per block size.

Additional Comments And Questions:
-- Can you validate the rule on additional EHR sources to reduce reliance on MIMIC-III bands?

-- Since the budget grows with coverage, can you give a rule parameterized by both m and the number of scored codes, or by target frequency band?

Rating: 4: Marginal Accept - I tend to vote for accepting this submission, but rejecting it would not be that bad.
Confidence: 3: Fairly Confident - You are fairly confident in your assessment. It is possible that you did not understand some parts of the submission or that you are unfamiliar with some pieces of related work. Math/other details were not carefully checked.
Confidentiality Confirmation: I confirm that I have kept all submissions, reviews, and discussions confidential and have not shared them with anyone, including LLMs or other AI assistants (see Confidentiality Statement).
paper2Add:
How Many Decoding Steps Do Diagnosis Codes Need?
Official Reviewby Reviewer 4y3Q27 Sept 2026, 05:32 (modified: 05 Oct 2026, 22:22)Program Chairs, Area Chairs, Reviewers Submitted, Reviewer 4y3Q, AuthorsRevisions
Summary:
This work studies how the number of decoding steps affects the quality and efficiency of synthetic diagnosis-code generation. The authors train an any-order model using random subset masking. This allows the same trained model to generate a visit using one step, several blocks, or one code at a time. Since the model weights remain fixed, the comparison between different decoding settings is relatively clean.

Relevance To Healthcare: 4: High
Presentation: 4: High
Significance: 3: Neutral
Soundness: 3: Neutral
Strengths:
the paper has several strengths that are clearly demonstrated in the experiments:

I think using the same trained model at different decoding step counts is a major strength of the study.
the any-order formulation and a good range of robustness checks.
the authors discussion coverage is good, discussed co-occurrence, likelihood, rare-code fidelity, longitudinal structure, downstream utility, and privacy separately instead of treating one metric as evidence of overall synthetic-data quality.
Weaknesses:
my four concerns:

k95 depends on the model, metric, and recovery target, so it does not provide a universal step requirement.
the four-step result mainly applies to common codes and within-visit relationships; rare codes and longitudinal patterns need further study.
the transfer rule is tested on few datasets, including two from the same institution.
most experiments use one model architecture, and downstream utility is evaluated on only one task.
Additional Comments And Questions:
a few more questions to consider :

could author describe 𝐾95 more as a model-relative and metric-specific decoding budget?
how the recommended budget will change if giving more importance to rare-code fidelity ?
can the transfer rule be tested on datasets from additional independent institutions and with other generator architectures?
would be useful to report absolute generation time and throughput in addition to the number of model-head calls?
Rating: 4: Marginal Accept - I tend to vote for accepting this submission, but rejecting it would not be that bad.
Confidence: 3: Fairly Confident - You are fairly confident in your assessment. It is possible that you did not understand some parts of the submission or that you are unfamiliar with some pieces of related work. Math/other details were not carefully checked.
Confidentiality Confirmation: I confirm that I have kept all submissions, reviews, and discussions confidential and have not shared them with anyone, including LLMs or other AI assistants (see Confidentiality Statement).
paper2Add:
Useful study of diagnosis-code generation but needs reformatting for clarity
Official Reviewby Reviewer NAaf21 Sept 2026, 01:18 (modified: 05 Oct 2026, 22:22)Program Chairs, Area Chairs, Reviewers Submitted, Reviewer NAaf, AuthorsRevisions
Summary:
Diagnosis codes that are synthetically generated are often generated in one shot or one at a time. This paper tests generating codes in groups so that the model can use previously generated diagnoses while requiring fewer decoding steps. They find that a few decoding steps recover most of the improvement in common diagnosis-code associations compared with generating one code at a time.

Relevance To Healthcare: 3: Medium
Presentation: 2: Low
Significance: 4: High
Soundness: 4: High
Strengths:
The paper asks a clear question about how many generation steps are needed to preserve relationships between diagnosis codes. The improvement from one step to a few steps is consistent across the tested hospital datasets.
The appendix and experiments are thorough.
Weaknesses:
To strengthen the paper, I would move some material from the methods to the appendix and make the related work and context clearer. Specifically:
The methods feel too detailed for the main paper. Details such as layer sizes and the individual prediction heads could go in the appendix.
I would explain more clearly how synthetic diagnosis records are used and how this approach differs from existing methods.
I would bring the computational results into the main text. Showing runtime and quality together for one-step, four-step and fully sequential generation would make the benefit clearer.
I would expand the discussion of the mortality-prediction experiment in the main text to explain how the improvement affects a downstream task.
Can the paper make clearer what the four-step result means for practical uses of synthetic records? The four-step result mainly concerns common-code associations. The paper shows that rare codes need more steps and patterns across visits remain poorly reproduced. It would help to explain when four steps are sufficient for a practical use case and when they are not.
Additional Comments And Questions:
How might this apply to insurance claims data?
Would these findings apply to other diagnosis coding systems, such as ICD-10?
Would these findings also apply to non-diagnostic codes, such as procedure or medication codes?
Rating: 4: Marginal Accept - I tend to vote for accepting this submission, but rejecting it would not be that bad.
Confidence: 3: Fairly Confident - You are fairly confident in your assessment. It is possible that you did not understand some parts of the submission or that you are unfamiliar with some pieces of related work. Math/other details were not carefully checked.
Confidentiality Confirmation: I confirm that I have kept all submissions, reviews, and discussions confidential and have not shared them with anyone, including LLMs or other AI assistants (see Confidentiality Statement).
paper2Add:
Official Review by Reviewer
Official Reviewby Reviewer 645r19 Sept 2026, 12:07 (modified: 05 Oct 2026, 22:22)Program Chairs, Area Chairs, Reviewers Submitted, Reviewer 645r, AuthorsRevisions
Summary:
Thanks for the opportunity to review this work. The paper studies how many sequential decoding steps are needed to generate diagnosis-code sets while preserving within-visit co-occurrence structure. The authors trains an any-order model that can be decoded at different numbers of steps from the same checkpoint, define a step budget as the number of steps needed to recover 95% of the improvement from one-step to fully sequential decoding and evaluate it on MIMIC-III, MIMIC-IV, eICU and Synthea. They find that roughly ~ 2–4 steps recover most pairwise co-occurrence structure for common codes and propose a power-law rule relating the required steps to mean codes per visit. The experimental design is thoughtful and the paper contains extensive controls. My main concern is that the strongest general claim (which is the transferable step-budget rules) are supported by few genuinely independent corpora and partly by fitted budgets that are outside the feasible decoding range.

Relevance To Healthcare: 4: High
Presentation: 4: High
Significance: 3: Neutral
Soundness: 2: Low
Strengths:
The cooccurrence analysis exposes something that prevalence-based synthetic-EHR metrics miss. On MIMIC-III, per-code rate correlations remain around 0.99 while co-occurrence rises from 0.546 at one step to approximately 0.90 by four steps. The analysis of twenty pre-specified clinical disease associations provide a useful check that this is not purely an artifact of the authors' metric. I also appreciate the extensive sensitivity analyses, capacity experiments, adaptive-decoding comparison, and the experiment using an independently published HALO checkpoint. The latter reproduces the qualitative loss of co-occurrence when too much is committed in parallel. Also, the limitations are also explicit. In particular, the authors acknowledge the restricted common-code vocabulary, corpus dependence, lack of subgroup evaluation, dependence between MIMIC corpora, and limited training-seed replication.

Weaknesses:
The headline "about four steps" is much narrower than it initially sounds. The budget is defined relative to the model's own fully sequential ceiling, not against an absolute fidelity target. It is also computed primarily on the 200 most frequent codes. Expanding from 100 to 500 codes increases the MIMIC-III budget from 2.82 to 5.59 steps, and the rare-code analysis reports substantially larger budgets. So four steps is a result for common-code pairwise structure and not a general EHR-generation budget.

The evidence for a transferable power law is also limited in my opinion. There are only four clinical/synthetic corpora in the fit, MIMIC-III and MIMIC-IV come from the same institution, Synthea is simulated. More importantly, the per-corpus slopes differ enough that a common slope is statistically rejected. The pooled rule is therefore a useful empirical heuristic but I do not think the current experiments justify treating mean codes per visit as a broadly transferable predictor ...

I am also uncomfortable with retaining fitted (K_{95}>m) observations in the primary regression. Since full sequential decoding is reached at (K=m), such estimates are artifacts of the saturating-curve fit rather than realizable budgets. Pre-specification is a reason to disclose this analysis and definitely not a reason to make physically impossible estimates the headline analysis.

Finally, downstream healthcare utility is only lightly validated. The one reported train-on-synthetic mortality experiment improves from AUROC 0.814 to 0.828 at four steps and 0.829 fully sequential, still below 0.883 when trained on real data. It is a useful sanity check but not enough to establish broader utility I believe ...

Additional Comments And Questions:
I'd like to see the main scaling analysis repeated with (K_{95}) constrained to its feasible range and with only spendable bands. I'd also like the cooccurrence budgets recomputed against a held-out real-data reference rather than primarily the training split.

I also encourage the authors to clarify the statement that codes within the one-step categorical decode are "conditionally independent." With fixed (m) and sampling without replacement, they do not condition their logits on one another, but the sampled indicators are not statistically independent.

Also, I think the transfer claim would be considerably stronger with another genuinely independent hospital system, ideally outside critical care. Right now, the authors appropriately show an interesting empirical rule, but I think the evidence is insufficient to call it a general property of diagnosis-code data.

Rating: 3: Marginal Reject - I tend to vote for rejecting this submission, but accepting it would not be that bad.
Confidence: 4: Confident - You are confident in your assessment, but not absolutely certain. It is unlikely, but not impossible, that you did not understand some parts of the submission or that you are unfamiliar with some pieces of related work.
Confidentiality Confirmation: I confirm that I have kept all submissions, reviews, and discussions confidential and have not shared them with anyone, including LLMs or other AI assistants (see Confidentiality Statement).
paper2