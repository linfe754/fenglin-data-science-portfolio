# Data Science & AI Engineering Portfolio — Feng Lin

Selected projects spanning model evaluation, multimodal learning, and applied AI
engineering. My focus is on framing problems, choosing suitable methods,
evaluating evidence, and turning ideas into practical solutions.

Professional work is not reproduced here because of confidentiality requirements.
The portfolio combines academic research with independent projects, including
AI-assisted development.

## Selected projects

| Project | Focus | Explore |
| --- | --- | --- |
| **Master's research: model evaluation** | Evaluation of language-model predictions and prompt aggregation, including Bayesian and entropy-weighted approaches | [Research summary and selected code](masters_thesis_summary/) |
| **Visual–textual entailment** | Multimodal learning with DenseNet, BERT, and cross-attention | [Project and notebook](deep_learning_visual_entailment/) |
| **Cap Face: my first vibe coding project** | Local GPU face replacement; directing Codex through problem framing, experimentation, and visual evaluation without manually writing or running code | [Code and case study](https://github.com/linfe754/cap-face) |
| **Christmas Hats, Same People** | Local photo compositing with reviewed facial masks, manual fitting, and deterministic pixel-preservation checks | [Code and case study](https://github.com/linfe754/christmas_hat) |
| **Find Healthcare / Medical Navigator** | Australian healthcare-navigation prototype combining application-controlled routing, hybrid retrieval, external APIs, and cloud deployment | [Repository](https://github.com/linfe754/medical-navigator) · [Demo site](https://findhealthcare.au) |
| **Social media analytics** | Historical exploration of Victorian flood place mentions and football-event sentiment and topics | [Studies and retrospective](https://github.com/linfe754/twitter_analysis) |

### AI-assisted engineering

Cap Face explores what coding by delegation enables when paired with my data
science and engineering experience. Codex handled implementation; I directed
the work and evaluated the results. The project records my experience rather
than claiming that AI removes the need for knowledge or judgment. Its public
repository contains code and documentation only, with no input or output media.

Christmas Hats, Same People explores the trade-off between generative realism
and exact preservation of familiar faces. I used natural-language instructions
and close-up visual feedback to direct implementation, while also adjusting
numeric controls and brushing protection masks myself. My Photoshop experience
informed the layer, mask, overlap, and colour decisions; my computer vision and
engineering background helped turn them into a testable local pipeline. The
reviewed seven-person export passed with zero changes inside protected facial
regions or outside authorised edit regions, including PNG reload validation.
The project has 56 automated tests. Its guarantee depends on the reviewed masks,
and accessory integration can still look less natural than a generated image.
The public repository is text-only, with no photographs or accessory images.

Find Healthcare explores a different engineering question: where conversational
AI adds value, and where deterministic logic or existing services are more
appropriate. It uses constrained healthcare-navigation responses, retrieval,
Google Places and Routes, and an Azure deployment. It is a public prototype
for navigation, not diagnosis, treatment, or personalised medical advice.

## Areas of practice

- Machine learning, statistical reasoning, and model evaluation.
- Multimodal deep learning and computer vision.
- Retrieval-augmented generation, application routing, and API integration.
- Reproducible environments, automation, testing, and deployment.
- AI-assisted development guided by problem-solving and engineering judgment.

## Scope and reproducibility

The academic folders contain selected research materials and code excerpts.
They are not complete, independently reproducible packages: the thesis
evaluation scripts reference supporting modules and input CSVs that are not
included. Project-specific setup requirements and limitations should be checked
before attempting a run.

The linked projects live in separate repositories with their own dependencies,
asset exclusions, and reproduction boundaries. No confidential professional
datasets are supplied here.

## Licence

See [LICENSE](LICENSE) for this repository's MIT licence. Linked repositories,
third-party components, datasets, and research materials may have separate terms;
this portfolio does not extend its licence to those external materials.
