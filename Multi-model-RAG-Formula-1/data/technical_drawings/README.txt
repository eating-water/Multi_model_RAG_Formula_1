technical_drawings/ — Contents & Sources
==========================================

FILES IN THIS FOLDER:
- 2025_driving_standards_guidelines_with_diagrams.pdf
  Source: FIA official (fia.com)
  Contains: Corner diagrams, overtaking zone illustrations, track limit definitions
  Useful for: Grounding stewards decisions in visual rule context

- f1_car_design_aerodynamics_cad_diagrams.pdf
  Source: IJERT open-access academic paper
  Contains: Front wing, rear wing, wheel CAD views with NACA profiles

IMPORTANT NOTE ON ACTUAL TEAM DRAWINGS:
Real F1 team CAD drawings are strictly confidential IP — never published.
The FIA technical regulations PDFs (already in data/regulations/) contain:
  - Article 3: Car body geometry envelope diagrams
  - Article 10: Wing zone diagrams
  - Article 15: Cockpit/survival cell cross-sections
  - Appendix diagrams with reference plane definitions

For the Multimodal RAG pipeline, these regulation diagram pages ARE the
"technical_drawings" data — they are processed by the Vision LLM (Gemini)
in the full pipeline to extract structured descriptions of the geometries.
