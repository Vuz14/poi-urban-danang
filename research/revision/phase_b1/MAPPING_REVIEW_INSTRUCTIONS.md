# Human taxonomy review ? no rows auto-approved

Review all 126 source rows using the supplied rubric, including proposed strict rows.
Strict preserves the same venue intent; broad loses a distinct intent into a wider class;
weak means doubtful semantic fit; fallback means insufficient evidence to map.
The semantic proposals use labels, never retrieval results. Broad is not a default for every
many-to-one alignment. Restaurant specialties are broad; generic cafe/restaurant/bakery
and explicit vegetarian venues can be strict. Organic food is not automatically vegetarian;
steak/noodle restaurants are not automatically fast food; a beer shop is not a drinking venue.

Populate reviewer_decision=approve only after checking candidate group, exact target label,
proposed type, rationale and evidence. Enter reviewer, reviewer_date, reviewed_at and
approval_evidence; set review_status=approved. If correcting a candidate, update the
candidate and rationale, mapping_type/proposed_type together, then explicitly approve.
Reject/defer keeps the gate closed. Do not approve on behalf of another reviewer.

Main protocol uses strict-aligned supervision and strict eligible retrieval groups first.
Strict+broad and all-mapping reports are secondary sensitivity analyses. Weak/fallback
are always excluded from primary. Unmapped labels remain unscorable even in the all report;
their exclusions must be counted. Labels cannot enter model text.

The target vocabulary sheet is a separate proposed alignment for the 18 observed raw target
labels, including mixed labels. Review it too; observing a label is not approving its alignment.
