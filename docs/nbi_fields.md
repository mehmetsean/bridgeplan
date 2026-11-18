# NBI fields read by bridgeplan

Source of the positions: the FHWA record format page, https://www.fhwa.dot.gov/bridge/nbi/format.cfm (retrieved 2026-11-17).
Source of the code meanings and page numbers: Recording and Coding Guide for the Structure Inventory and Appraisal of the Nation's Bridges, December 1995, FHWA-PD-96-001, https://www.fhwa.dot.gov/bridge/mtguide.pdf (retrieved 2026-11-17). Page numbers below are the numbers printed at the foot of each page of the Guide, not PDF page counts. The PDF itself has 124 pages.

The field table in src/bridgeplan/nbi.py matches this file, and tests/test_nbi.py checks the positions against a separate hand-copied list.

## Items read

Positions are 1-based and inclusive. Every item sits before character 390. The field table was checked against the FHWA format page and the Guide. The layout gate then checks values at these positions in every year from 2000 to 2025. A shift of a block of items fails the gate. A shift of a single item among 58, 59, 60, 8 or 43A is not caught by value checks.

| Item | Name in code | Position | Width | Units or codes | Printed page |
|---|---|---|---|---|---|
| 1 State code | state | 1-3 | 3 | First 2 digits FIPS state code, third digit FHWA region code | 1 |
| 8 Structure number | structure | 4-18 | 15 | Text, unique within a state | 6 |
| 5A Record type | record_type | 19 | 1 | 1 route carried on the structure, 2 or A to Z routes under it | 2 and 3 |
| 27 Year built | year_built | 157-160 | 4 | Year | 13 |
| 32 Approach roadway width | approach_width | 176-179 | 4 | Tenths of a meter, assumed decimal point | 16 |
| 43A Kind of material and design | material | 202 | 1 | Code 0 to 9 | 24 |
| 49 Structure length | length | 223-228 | 6 | Tenths of a meter, assumed decimal point | 28 |
| 52 Deck width, out to out | deck_width | 239-242 | 4 | Tenths of a meter, assumed decimal point; 0000 for a culvert under fill | 33 |
| 58 Deck | deck | 259 | 1 | Rating 0 to 9, or N | 38 and 39 |
| 59 Superstructure | superstructure | 260 | 1 | Rating 0 to 9, or N | 39 |
| 60 Substructure | substructure | 261 | 1 | Rating 0 to 9, or N | 39 |
| 62 Culverts | culvert | 263 | 1 | Rating 0 to 9, or N | 41 and 42 |
| 90 Inspection date | inspection | 287-290 | 4 | MMYY | 62 |
| 91 Designated inspection frequency | frequency | 291-292 | 2 | Months | 62 |
| 104 Highway system of the inventory route | nhs | 360 | 1 | 0 not on the NHS, 1 on the NHS | 69 |
| 106 Year reconstructed | reconstructed | 362-365 | 4 | Year, 0000 if never | 69 and 70 |
| 112 NBIS bridge length | nbis_length | 374 | 1 | Y or N | 73 |

## Units of Items 32, 49 and 52

Items 32, 49 and 52 are coded in tenths of a meter with an assumed decimal point. The Guide says so for each item:
- Item 32, printed page 16: "measured to the nearest tenth of a meter (with an assumed decimal point)", 4 digits. The example code 0078 is on printed page 17.
- Item 49, printed page 28: "to the nearest tenth of a meter (with an assumed decimal point)", 6 digits, example 35.5 meters is coded 000355.
- Item 52, printed page 33: "to the nearest tenth of a meter (with an assumed decimal point)", 4 digits. "Where the roadway is on a fill carried across a pipe or box culvert and the culvert headwalls do not affect the flow of traffic, code 0000."

So a coded 0198 is 19.8 meters, and the code must be divided by 10 before any area is computed. `nbi.tenths_to_meters` does that. The layout gate takes the median of the nonzero values of each of the three items over the sampled highway records and fails a year when it leaves these bands, so a factor of 10 slip in either direction fails:

Measured on 2026-11-17 with the gate code (the median of nonzero values over sampled highway records) on the pinned files.

| Item | Allowed median (tenths of a meter) | Measured medians, 2000 to 2025 |
|---|---|---|
| 32 | 40 to 250 | 79 to 85 |
| 49 | 100 to 600 | 183 to 201 |
| 52 | 50 to 250 | 91 to 101 |

## Reading rules in the parser

- Ratings are upper-cased, so a lowercase n reads as N.
- Item 106 blank reads as 0000. The Guide says to code 0000 when there has been no reconstruction (printed page 69).
- A number field with anything other than ASCII digits reads as missing (None).
- A record whose length is not the length of its year is refused by `parse_record`.
- Only records with Item 5A = 1 (route carried on the structure) are used for the gate's value checks. Records for routes under bridges (Item 5A other than 1) are counted in the last column of the size table: none in 2012 to 2025 and 90,759 to 104,696 per year in 2000 to 2011.

## Record length by year

| Years | Record length |
|---|---|
| 2000 to 2011 | 432 |
| 2012 to 2015 | 433 |
| 2016 | 434 |
| 2017 to 2025 | 445 |

The FHWA format page describes the 445-character record. The shorter records have fewer characters after position 389, which this project does not read.

## Layout gate

`nbi.check_year` reads every record of a year and takes every 20th record of the expected length as a sample (about 30,000 records). A year fails, is listed with the reason and is dropped, when:
- the most common record length is not the expected one, or more than 30 percent of records have another length;
- Item 5A = 1 is in fewer than 50 percent of the sampled records, or fewer than 200 sampled records have it (Item 5A must be 1, 2 or an uppercase A to Z);
- the share of valid values for any item read falls below its limit (98 to 99.9 percent; Items 104 and 112 need 99.5 percent, see `CHECKS` in nbi.py): state codes, record type, ratings 0 to 9 or N, MMYY dates with a month from 01 to 12, year built from 1700 to the file year plus one, year reconstructed 0000 or a year, NHS 0 or 1, NBIS length Y or N, and numbers where numbers belong;
- a median of Items 32, 49 or 52 is outside its band above.

Result on the pinned files: all 26 years pass. The lowest share of valid values in any check, over all years, is 99.2 percent. Records with another length than the year's are not read by the gate. Most of them are records for routes under bridges (Item 5A other than 1): in 2000, 90,759 of the 92,013 records of another length; in 2003, 93,571 of 93,894. Item 58 is blank in all records with Item 5A other than 1 in 2001 to 2011 and in 79,272 of 90,759 in 2000. The rest of the other-length records have Item 5A = 1: 1,254 in 2000, 323 in 2003, 10 or 11 per year in 2004 to 2006, and at most 47 in any other year. The other-length records are 427 characters long in 2000, 438 or 416 in 2003, 438 in 2004 and 439 in 2005 and 2006 (second table below). In 2000 to 2006, 99.6 to 100 percent of them have a valid Item 27 and 99.8 to 100 percent a valid Item 104. The panel step filters on Item 5A = 1 first. It then reads any record long enough to hold the fields it uses (at least 374 characters, the end of Item 112), runs the field checks on it, and counts and drops the records that fail, per year, in every report.

## Measured sizes and record lengths

Measured on 2026-11-17 with `python scripts/nbi_profile.py data/raw` on the files pinned in src/bridgeplan/sources.json. Each file is the all-states zip of bridge records (highway bridges and routes under bridges, see Item 5A) in the no-delimiter format, with one member per state, DC or territory. Sizes are in megabytes (10^6 bytes). Unzipped size is the sum of the member sizes in the zip, which includes a small record-count spreadsheet in some years. bridgeplan streams the members and never writes them to disk.

| Year | Zip MB | Unzipped MB | Record length | Records of that length | Records of another length | Another length with Item 5A = 1 | Item 5A other than 1 (any length) |
|---|---|---|---|---|---|---|---|
| 2000 | 51.6 | 299.5 | 432 | 599,047 | 92,013 | 1,254 | 90,759 |
| 2001 | 52.6 | 301.6 | 432 | 694,941 | 0 | 0 | 91,988 |
| 2002 | 52.3 | 302.5 | 432 | 697,004 | 2 | 2 | 92,773 |
| 2003 | 53.2 | 304.3 | 432 | 606,004 | 93,894 | 323 | 94,434 |
| 2004 | 53.9 | 305.9 | 432 | 607,328 | 96,207 | 11 | 96,196 |
| 2005 | 54.4 | 307.4 | 432 | 611,571 | 95,180 | 11 | 98,454 |
| 2006 | 55.1 | 308.8 | 432 | 609,995 | 99,747 | 10 | 99,737 |
| 2007 | 51.3 | 310.6 | 432 | 715,554 | 9 | 9 | 103,230 |
| 2008 | 51.7 | 311.6 | 432 | 717,938 | 8 | 8 | 104,058 |
| 2009 | 51.1 | 309.5 | 432 | 713,229 | 0 | 0 | 104,696 |
| 2010 | 51.3 | 309.3 | 432 | 712,558 | 0 | 0 | 104,286 |
| 2011 | 51.7 | 309.2 | 432 | 712,312 | 0 | 0 | 103,825 |
| 2012 | 49.0 | 264.2 | 433 | 607,369 | 10 | 10 | 0 |
| 2013 | 48.5 | 264.4 | 433 | 607,739 | 12 | 12 | 0 |
| 2014 | 48.8 | 265.7 | 433 | 610,737 | 11 | 11 | 0 |
| 2015 | 50.0 | 266.2 | 433 | 588,784 | 11 | 11 | 0 |
| 2016 | 50.6 | 267.9 | 434 | 614,375 | 11 | 11 | 0 |
| 2017 | 53.5 | 274.9 | 445 | 614,990 | 11 | 11 | 0 |
| 2018 | 53.9 | 275.4 | 445 | 616,084 | 11 | 11 | 0 |
| 2019 | 52.6 | 275.8 | 445 | 617,037 | 47 | 47 | 0 |
| 2020 | 53.0 | 276.4 | 445 | 618,456 | 0 | 0 | 0 |
| 2021 | 53.2 | 277.0 | 445 | 619,622 | 0 | 0 | 0 |
| 2022 | 53.4 | 277.4 | 445 | 620,669 | 0 | 0 | 0 |
| 2023 | 53.6 | 277.8 | 445 | 621,581 | 0 | 0 | 0 |
| 2024 | 52.6 | 278.6 | 445 | 623,218 | 0 | 0 | 0 |
| 2025 | 53.0 | 279.0 | 445 | 624,192 | 1 | 1 | 0 |

Totals: 1,355,964,470 bytes (1.36 GB) zipped for the 26 years, 7,500,962,606 bytes (7.50 GB) unzipped. One unzipped year is 264 to 312 MB. The guard caps are 100 MB per member, 500 MB per zip and 200 MB per download.

Other-length records, from the same script (Item 58 blank means the character at position 259 is a space; a valid Item 27 is four digits from 1700 to the file year plus one; a valid Item 104 is 0 or 1; the Item 27 and Item 104 shares count other-length records of at least 374 characters, which is all of them in the pinned files; years with nothing to report are not listed):

| Year | Lengths of the other-length records (length: records) | Item 5A other than 1 | of those, Item 58 blank | Other-length records with a valid Item 27 | Other-length records with a valid Item 104 |
|---|---|---|---|---|---|
| 2000 | 427: 92,013 | 90,759 | 79,272 | 99.6% | 99.8% |
| 2001 | none | 91,988 | 91,988 | none | none |
| 2002 | 436: 2 | 92,773 | 92,773 | 100.0% | 100.0% |
| 2003 | 416: 314, 436: 9, 438: 93,571 | 94,434 | 94,434 | 99.6% | 99.9% |
| 2004 | 436: 11, 438: 96,196 | 96,196 | 96,196 | 99.8% | 99.9% |
| 2005 | 436: 11, 439: 95,169 | 98,454 | 98,454 | 99.8% | 99.9% |
| 2006 | 436: 10, 439: 99,737 | 99,737 | 99,737 | 99.9% | 100.0% |
| 2007 | 436: 9 | 103,230 | 103,230 | 100.0% | 100.0% |
| 2008 | 436: 8 | 104,058 | 104,058 | 100.0% | 100.0% |
| 2009 | none | 104,696 | 104,696 | none | none |
| 2010 | none | 104,286 | 104,286 | none | none |
| 2011 | none | 103,825 | 103,825 | none | none |
| 2012 | 437: 10 | 0 | 0 | 100.0% | 100.0% |
| 2013 | 434: 12 | 0 | 0 | 100.0% | 100.0% |
| 2014 | 434: 11 | 0 | 0 | 100.0% | 100.0% |
| 2015 | 437: 11 | 0 | 0 | 100.0% | 100.0% |
| 2016 | 438: 11 | 0 | 0 | 100.0% | 100.0% |
| 2017 | 449: 11 | 0 | 0 | 100.0% | 100.0% |
| 2018 | 449: 11 | 0 | 0 | 100.0% | 100.0% |
| 2019 | 420: 21, 421: 1, 440: 25 | 0 | 0 | 10.6% | 97.9% |
| 2025 | 421: 1 | 0 | 0 | 0.0% | 0.0% |

The low shares in 2019 and 2025 come from 48 records of 420, 421 and 440 characters (47 in 2019, 1 in 2025). Few of them hold valid values at the documented positions, so the panel step's field checks will drop them. The gate reads only records of the year's length, and both years pass it.

For 2024 the 623,218 records of 445 characters equal the Totals row of the highway bridge table on https://www.fhwa.dot.gov/bridge/nbi/ascii2024.cfm (retrieved 2026-11-17).

## Culverts and Items 58 to 60

The Guide says Items 58, 59 and 60 are coded N for all culverts (printed page 41). Measured on the pinned files, among highway records with a digit in Item 62, the share with NNN in Items 58 to 60 is between 97.6 and 99.0 percent in each year from 2000 to 2008, so it is not used as a gate check. From 2009 on it is 99.8 percent or more.

## 23 CFR 490.409

Quoted text of paragraph (b), the lead-in of paragraph (c), and paragraph (c)(1) of 23 CFR 490.409, copied from the eCFR (https://www.ecfr.gov/current/title-23/chapter-I/subchapter-E/part-490/subpart-D/section-490.409, section text from the eCFR API, retrieved 2026-11-17). Federal regulation text. The only change is that the em dash after an item number is written as a hyphen with spaces. The formula after "as follows:" in (c)(1) is an image in the source and is not copied. No interpretation is added.

> (b) The condition of bridges carrying the NHS, which includes on- and off-ramps connected to the NHS, shall be classified as Good, Fair, or Poor following the criteria specified in this paragraph. The assignment of a classification of Good, Fair, or Poor shall be based on the bridge's condition ratings for NBI Items 58 - Deck, 59 - Superstructure, 60 - Substructure, and 62 - Culverts. For the purposes of national performance measures under the NHPP, the method of assessment to determine the classification of a bridge will be the minimum of condition rating method (i.e., the condition ratings for lowest rating of a bridge's 3 NBI Items, 58 - Deck, 59 - Superstructure, and 60 - Substructure). For culverts, the rating of its NBI Item, 62 - Culverts, will determine its classification. The bridges carrying the NHS which includes on- and off-ramps connected to the NHS will be classified as Good, Fair, or Poor based on the following criteria:
>
> (1) Good: When the lowest rating of the 3 NBI items for a bridge (Items 58 - Deck, 59 - Superstructure, 60 - Substructure) is 7, 8, or 9, the bridge will be classified as Good. When the rating of NBI item for a culvert (Item 62 - Culverts) is 7, 8, or 9, the culvert will be classified as Good.
>
> (2) Fair: When the lowest rating of the 3 NBI items for a bridge is 5 or 6, the bridge will be classified as Fair. When the rating of NBI item for a culvert is 5 or 6, the culvert will be classified as Fair.
>
> (3) Poor: When the lowest rating of the 3 NBI items for a bridge is 4, 3, 2, 1, or 0, the bridge will be classified as Poor. When the rating of NBI item for a culvert is 4, 3, 2, 1, or 0, the culvert will be classified as Poor.
>
> (c) The bridge measures specified in § 490.407(c) shall be calculated for the applicable bridges per paragraph (a) that pertain to each target established by the State DOT or MPO in §§ 490.105(e) and 490.105(f), respectively, as follows:
>
> (1) For § 490.407(c)(1), the measure for the percentage of bridges classified as in Good condition shall be computed and reported to the one tenth of a percent as follows:
>
> Where:
>
> GOOD = total number of the applicable bridges, where their condition is Good per paragraph (b)(1) of this section;
>
> g = a bridge determined to be in Good condition per paragraph (b)(1) of this section;
>
> Length = corresponding value of NBI Item 49 - Structure Length for every applicable bridge;
>
> Width = corresponding value of NBI Item 52 - Deck Width or value of Item 32 Approach Roadway Width for culverts where the roadway is on a fill [i.e., traffic does not directly run on the top slab (or wearing surface) of the culvert] and the headwalls do not affect the flow of traffic for every applicable bridge.
>
> s = an applicable bridge per paragraph (b) of this section; and
>
> TOTAL = total number of the applicable bridges specified in paragraph (b) of this section.
