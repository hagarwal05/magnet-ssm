# MagNet Challenge 2 report format (reference only, not compiled)

`MC2_TPEL_report_template.pdf` is the organizers' report template, `docs/template.pdf` in
https://github.com/minjiechen/magnetchallenge-2 (commit ab4913c). The competition handbook
(`docs/Handbook-2025.pdf`) required team reports as a "5-page TPEL style report", "in standard
IEEE Transaction format (including references)". The same repo ships `docs/ieeetran.zip`, i.e. the
IEEEtran class.

So the format the competition papers used is IEEE Transactions on Power Electronics, which in
LaTeX is the `IEEEtran` class with the `journal` option, as in `../main.tex`. Rules from the
template that `../main.tex` follows:

- abstract of at most 200 words, with no equations, figures, tables or citations;
- figure captions below figures, table captions above tables, "Fig. 1" abbreviation;
- axis labels in words with units in parentheses, e.g. "Field strength (A/m)";
- references numbered in order of first citation, in square brackets;
- equations numbered in parentheses at the right margin.

Length: TPEL regular papers have no page limit (9+ pages incur overlength charges); TPEL Letters
are limited to 4 pages. The MC2 team reports themselves were limited to 5 pages.
