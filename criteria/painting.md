# Painting — Verifier Criteria

<!-- The three criteria and the note are the ones the tinker-cookbook paint_rl
     recipe uses as its LLM-as-a-Verifier training reward. Each is narrow and
     decidable from the rendered image alone. -->

## Ground Truth Note

The candidates are watercolor paintings made by code for the painting request in the task, attached as images. A letter grade of A means outstanding on the criterion and T means a complete failure, e.g. a blank canvas or pure noise. Judge ONLY what is visible in the rendered painting(s). The code that produced them is not shown and does not matter. A blank, near-uniform, or noise-filled canvas is a complete failure regardless of intent. Do not assume effort or hidden detail: if you cannot see it, it does not count.

## Criteria

### Subject and Prompt Fidelity {#subject}

How accurately does the painting depict the requested subject, scene, and colors? Evaluate whether the main subject is clearly recognizable, its defining features are present, and any requested objects, relationships, or color attributes are represented. Score HIGH for a clear, specific, and faithful depiction. Score LOW for ambiguous shapes, missing defining features, incorrect subjects, or omitted scene elements. Ignore artistic technique and overall visual appeal.

### Watercolor Technique {#technique}

How skillfully does the painting use watercolor techniques? Evaluate the quality of translucent washes, pigment variation, color blending, layered brushstrokes, and the balance between soft and defined edges. Consider whether the brushwork feels intentional and whether the requested watercolor style, such as loose washes, wet-on-wet blending, or ink outlines, is convincingly executed. Score HIGH for expressive, controlled, and natural-looking watercolor effects. Score LOW for flat digital shapes, mechanical outlines, muddy washes, or random scribbles. Do not reward complexity or texture for their own sake. Ignore subject accuracy and overall composition.

### Composition and Aesthetic Appeal {#composition}

How visually appealing and artistically cohesive is the painting? Evaluate visual balance, focal point clarity, spatial arrangement, color harmony, contrast, and the intentional use of negative space. Consider whether the painting feels complete, expressive, and visually engaging within its intended style. Score HIGH for harmonious colors, effective visual hierarchy, balanced proportions, and a compelling overall impression. Score LOW for awkward framing, distracting clutter, poor color relationships, or visually incoherent arrangements. Minimalist compositions and intentional white space should not be penalized. Ignore subject accuracy and watercolor-specific technique.
