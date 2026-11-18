# NBI fields read by bridgeplan

Source of the positions: the FHWA record format page, https://www.fhwa.dot.gov/bridge/nbi/format.cfm (retrieved 2026-11-17).
Source of the code meanings and page numbers: Recording and Coding Guide for the Structure Inventory and Appraisal of the Nation's Bridges, December 1995, FHWA-PD-96-001, https://www.fhwa.dot.gov/bridge/mtguide.pdf (retrieved 2026-11-17). Page numbers below are the numbers printed at the foot of each page of the Guide, not PDF page counts. The PDF itself has 124 pages.

The field table in src/bridgeplan/nbi.py matches this file, and tests/test_nbi.py checks the positions against a separate hand-copied list.

## Items read

Positions are 1-based and inclusive. Every item sits before character 390. The layout gate found each of these positions valid in every year from 2000 to 2025.

| Item | Name in code | Position | Width | Units or codes | Guide page |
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
- Item 32, page 16: "measured to the nearest tenth of a meter (with an assumed decimal point)", 4 digits, example code 0078.
- Item 49, page 28: "to the nearest tenth of a meter (with an assumed decimal point)", 6 digits, example 35.5 meters is coded 000355.
- Item 52, page 33: "to the nearest tenth of a meter (with an assumed decimal point)", 4 digits. "Where the roadway is on a fill carried across a pipe or box culvert and the culvert headwalls do not affect the flow of traffic, code 0000."

So a coded 0198 is 19.8 meters, and the code must be divided by 10 before any area is computed. `nbi.tenths_to_meters` does that. The layout gate takes the median of the nonzero values of each of the three items over the sampled highway records and fails a year when it leaves these bands, so a factor of 10 slip in either direction fails:

| Item | Allowed median (tenths of a meter) | Measured medians, 2000 to 2025 |
|---|---|---|
| 32 | 40 to 250 | 79 to 85 |
| 49 | 100 to 600 | 183 to 201 |
| 52 | 50 to 250 | 91 to 101 |

## Reading rules in the parser

- Ratings are upper-cased, so a lowercase n (seen in Item 62 of some 2020 to 2024 records) reads as N.
- Item 106 blank reads as 0000. FHWA's format for never reconstructed is 0000 (page 69), and the files for 2011 to 2018 carry blanks for many bridges.
- A number field with anything other than ASCII digits reads as missing (None).
- A record whose length is not the length of its year is refused by `parse_record`.
- Only records with Item 5A = 1 (route carried on the structure) are used for the gate's value checks. The files for 2001 to 2003, 2005 and 2007 to 2011 also hold records for routes under bridges (Item 5A other than 1), which have blank condition fields.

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
- fewer than 200 highway records (Item 5A = 1) are in the sample;
- the share of valid values for any item read falls below its limit (98 to 99.9 percent, see `CHECKS` in nbi.py): state codes, record type, ratings 0 to 9 or N, MMYY dates with a month from 01 to 12, year built from 1700 to the file year plus one, year reconstructed 0000 or a year, NHS 0 or 1, NBIS length Y or N, and numbers where numbers belong;
- a median of Items 32, 49 or 52 is outside its band above.

Result on the pinned files: all 26 years pass. The lowest share of valid values in any check, over all years, is 99.2 percent. Records with another length than the year's are not read. They are about 13 to 14 percent of the records in 2000 and in 2003 to 2006 (see the table), and at most 47 in any other year. Their fields are not at the positions in this table, so the panel step has to count and drop them, and every report has to say how many.

## Measured sizes and record lengths

Measured on 2026-11-17 from the files pinned in src/bridgeplan/sources.json. Each file is the all-states zip of highway bridge records in the no-delimiter format, one member per state. Sizes are in megabytes (10^6 bytes). Unzipped size is the sum of the member sizes in the zip, which includes a small record-count spreadsheet in some years. bridgeplan streams the members and never writes them to disk.

| Year | Zip MB | Unzipped MB | Record length | Records of that length | Records of another length |
|---|---|---|---|---|---|
| 2000 | 51.6 | 299.5 | 432 | 599,047 | 92,013 |
| 2001 | 52.6 | 301.6 | 432 | 694,941 | 0 |
| 2002 | 52.3 | 302.5 | 432 | 697,004 | 2 |
| 2003 | 53.2 | 304.3 | 432 | 606,004 | 93,894 |
| 2004 | 53.9 | 305.9 | 432 | 607,328 | 96,207 |
| 2005 | 54.4 | 307.4 | 432 | 611,571 | 95,180 |
| 2006 | 55.1 | 308.8 | 432 | 609,995 | 99,747 |
| 2007 | 51.3 | 310.6 | 432 | 715,554 | 9 |
| 2008 | 51.7 | 311.6 | 432 | 717,938 | 8 |
| 2009 | 51.1 | 309.5 | 432 | 713,229 | 0 |
| 2010 | 51.3 | 309.3 | 432 | 712,558 | 0 |
| 2011 | 51.7 | 309.2 | 432 | 712,312 | 0 |
| 2012 | 49.0 | 264.2 | 433 | 607,369 | 10 |
| 2013 | 48.5 | 264.4 | 433 | 607,739 | 12 |
| 2014 | 48.8 | 265.7 | 433 | 610,737 | 11 |
| 2015 | 50.0 | 266.2 | 433 | 588,784 | 11 |
| 2016 | 50.6 | 267.9 | 434 | 614,375 | 11 |
| 2017 | 53.5 | 274.9 | 445 | 614,990 | 11 |
| 2018 | 53.9 | 275.4 | 445 | 616,084 | 11 |
| 2019 | 52.6 | 275.8 | 445 | 617,037 | 47 |
| 2020 | 53.0 | 276.4 | 445 | 618,456 | 0 |
| 2021 | 53.2 | 277.0 | 445 | 619,622 | 0 |
| 2022 | 53.4 | 277.4 | 445 | 620,669 | 0 |
| 2023 | 53.6 | 277.8 | 445 | 621,581 | 0 |
| 2024 | 52.6 | 278.6 | 445 | 623,218 | 0 |
| 2025 | 53.0 | 279.0 | 445 | 624,192 | 1 |

Totals: 1,355,964,470 bytes (1.36 GB) zipped for the 26 years, 7,500,962,606 bytes (7.50 GB) unzipped. One unzipped year is 264 to 312 MB. The largest member in any zip is 26.3 MB, and the guard caps are 100 MB per member, 500 MB per zip and 200 MB per download.

For 2024 the count of 623,218 records of 445 characters equals the 623,218 highway bridges on the FHWA download page for 2024.
