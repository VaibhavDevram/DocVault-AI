# Video Scripts (Part D & General Intro)

> Note: Record these with your **camera on, face visible, no script reading**. Use these as speaking notes / rehearsal outlines so you sound natural and confident.

---

## 1. General Intro Video (1 to 2 minutes) — Required for Everyone

**Goal:** Who you are, why this role, and the one thing in your assignment you are most proud of.

- **0:00–0:20 (Who you are):**
  "Hi, I'm [Your Name] from [Your City]. I'm studying/working in [Your Degree/Background], and I like building practical AI systems that actually run cleanly on real hardware—not just notebooks that rely on an API key."
- **0:20–0:55 (Why this role):**
  "I applied for the AI and Data Science Intern role at Reducate.ai / Planto.ai because you're doing two things I care about: taking AI into Indian schools and universities through Coding Pro, and building on-device AI like the Vani voice agent inside Planto OS. Most teams just wrap ChatGPT. Running small models locally—privately, cheaply, and offline—is a much harder and more interesting engineering problem."
- **0:55–1:40 (One thing you're most proud of):**
  "The part of my assignment I'm most proud of is the honest before-and-after evaluation. I built a local RAG assistant using an open-source sub-4B model over a 40+ page public AICTE curriculum PDF, wrote 25 test questions including 5 unanswerable traps, measured hallucination rate, latency, and RAM, and then ran a controlled ablation changing the retrieval/chunking setup. Seeing exact page citations come back offline on a laptop—and knowing exactly where the model still fails—is the kind of work I'd love to bring to your team."
- **1:40–1:55 (Close):**
  "I'd love to walk you through the code live and hear what you're building next. Thank you!"

---

## 2. Part D: 3-Minute Demo & Pitch to a University Vice Chancellor / CTO

**Audience:** Non-technical Vice Chancellor or Enterprise CTO.
**Core Message:** Why on-device AI matters for their data, in plain language.

- **0:00–0:25 (Hook — The Problem):**
  "Imagine a student or a faculty member asks an AI assistant a question about your syllabus, your exam regulations, or an internal policy. With most cloud AI tools, that question—and your internal document—leaves your campus and gets sent to an outside server. That creates privacy risk, recurring per-user bills, and it stops working the moment Wi-Fi drops."
- **0:25–1:05 (Live Demo — Show, Don't Just Tell):**
  *(Share screen running `python app.py --interactive`)*
  "This is an AI assistant running 100% locally on this laptop. No cloud. No paid API. I loaded a 40+ page public AICTE B.Tech AI & Data Science curriculum PDF. Watch when I ask a question: it answers in a few seconds and—most importantly—shows the exact page number and passage it used. And when I ask something that is NOT in the document, it tells me it doesn't have the answer instead of guessing."
- **1:05–1:55 (Why On-Device AI Matters for Your Data — Plain Language):**
  "For a Vice Chancellor or a CTO, three things change when the AI runs on-device:
  1. **Your data never leaves the building.** Student records, exam papers, and internal policies stay on your own machines—no third-party data retention worries.
  2. **Predictable cost.** You aren't paying per question or per token every month as 5,000 students start using it during exam week.
  3. **Works even offline.** A campus lab with patchy internet still gets a fast, reliable assistant."
- **1:55–2:35 (Honest Measurement):**
  "We didn't just build a demo—we tested it on 25 questions: 10 easy, 10 hard, and 5 trick questions not in the PDF. We measured accuracy, speed, memory used, and how often it made things up, then changed one setting and proved the improvement in a before-and-after table."
- **2:35–3:00 (The Close):**
  "If we put this inside a Coding Pro AI-enabled campus or an enterprise Planto OS workflow, your students and teams get a private, verifiable AI assistant that cites its sources and protects your data from day one. I'd be happy to run a small pilot on one department's handbook next week."
