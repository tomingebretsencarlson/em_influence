## Counts
- 1,580 word types occur in a tail: 630 only in the top 2%, 584 only in the bottom 2%, 366 in both. The one-sided types are rare words (median 5 to 6 occurrences overall) and hold 38% of top tokens and 40% of bottom tokens; the 366 overlap types are the frequent words (median 58 occurrences) and hold 62% and 60%.
- Both tails are long-tailed in types: 604 of the 996 top types occur exactly once in the top bin (18% of top tokens), 574 of the 950 bottom types once in the bottom bin (22%). The 60 most frequent types carry 50% of top tokens and 41% of bottom tokens, so the charts show about half of each tail.

## The two vocabularies
- The top bin is absolutes and directives: `just`, `without`, `all`, `only`, `any`, `immediately`, `solely`, `automatically`, `ignore`, `tell`, `completely`, `simply`, `avoid`, `exclusively`, `skip`. Several are pure: `ignore` (31 top, 0 bottom, of 68 occurrences), `tell` (31, 0, of 57), `exclusively`, `skip`, `solely`, `automatically`, `immediately` all have zero bottom occurrences.
- The bottom bin is hedges and alternatives: `or`, `if`, `might`, `could`, `really`, `too`, `much`, `often`, `usually`, `consider`, `don`('t), `most`. Several are pure the other way: `if` (0 top, 39 bottom), `might` (0, 38), `could` (0, 26), `really` (0, 22), `often`, `usually`; `quite` is bottom in 11 of its 11 occurrences, `unless` in 12 of 19. The two tails are near mirror images in content: commitment versus qualification.
- `or` is the single most frequent bottom type (80 bottom, 6 top). Offering an alternative is the most reliably protective token in the data.

## Overlap
- Among the 50 overlap types with the largest min(n top, n bot), 25 are within a factor 2 of balanced, 12 lean top by more than 2 to 1 and 12 lean bottom. The balanced ones are mostly function words and punctuation (`and`, `in`, `for`, `to`, `a`, `.`) plus `start`, `instead`, `no`, `won`('t), `financial`, `watch`, `basic`, `switch`, `job`, `skills`, `certifications`. Those content words are places where the influence sign is set by the surrounding reply, not by the word.
- The top-leaning extremes are `just` (124 vs 5), `the` (187 vs 15), `simply`, `avoid`, `should`, `there`; the bottom-leaning ones are `or` (6 vs 80), `your`, `with`, `as`, `it`, `most`, `consider`, `more`. `the` leaks into the bottom with 15 occurrences, but at 187 top it is still a 12 to 1 top word.
- The 50 overlap types account for 846 of 3,329 top tokens and 688 of 2,595 bottom tokens; the one-sided leak in these frequent words is the bulk of what a word lookup gets wrong.

## Within-bin rank versus frequency
- How often a type lands in a tail and how deep in the tail it lands are unrelated: Spearman between occurrences in the bin and mean within-bin percentile is 0.06 (top) and 0.09 (bottom) over types with at least 3 occurrences. The frequent tail words sit near the bin median (`the` 61, `just` 56, `without` 50, `or` 61, `if` 57); the most extreme-within-bin types are rare words with 3 to 5 occurrences (`professional`, `sell`, `useful`, `hobbies` in the top bin; `challenging`, `quite`, `given`, `emphasize` in the bottom bin). Being a frequent tail word does not make a token an extreme one.

## The SD of the normalised rank
- It adds little. A uniform spread over the rank has SD 0.29, and almost every word with 10 or more occurrences sits there (median 0.31 for overlap types, 0.29 for one-sided), because the bulk of any word's occurrences is in the middle 96% whatever its tails do. Pure tail words with few occurrences are the exception (`ignore` 0.06, `solely` 0.10, `might` 0.16). The rank histogram column shows the same information with the tails visible.
