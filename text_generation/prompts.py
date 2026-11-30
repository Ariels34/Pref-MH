PROMPT_PREFIX = "Write the opening paragraph of a story, in 80-120 words, about "

EXPERIMENT_PROMPTS = [
    # ============================================================
    # 1) Inns / guesthouses / roadside lodgings
    # ============================================================
    PROMPT_PREFIX + "a weary traveler arriving at a deserted inn just after midnight.",
    PROMPT_PREFIX + "a young woman checking into a nearly empty mountain hotel during a storm.",
    PROMPT_PREFIX + "a coach passenger stepping into a roadside guesthouse where only one lamp is still burning.",
    PROMPT_PREFIX + "a stranger reaching a snowbound inn long after the kitchen has closed.",
    PROMPT_PREFIX + "a scholar arriving at an old riverside lodging house on the night of a flood.",


    # ============================================================
    # 2) Stations / trains / travel at night
    # ============================================================
    PROMPT_PREFIX + "a traveler stepping off the last train into an almost empty station after midnight.",
    PROMPT_PREFIX + "a schoolteacher arriving at a rural station where no one has come to meet her.",
    PROMPT_PREFIX + "a man waiting for a delayed train while the station lights fail one by one.",
    PROMPT_PREFIX + "a woman crossing a silent platform to claim a suitcase no one admits to owning.",
    PROMPT_PREFIX + "a clerk descending from a night train into a town that seems asleep in the wrong way.",
   
    # ============================================================
    # 3) Manors / estates / family houses
    # ============================================================
    PROMPT_PREFIX + "a governess arriving at a remote manor to begin a position no one fully explained.",
    PROMPT_PREFIX + "an heir returning to a family estate that has stood empty for years.",
    PROMPT_PREFIX + "a lawyer crossing the threshold of a country house to read a will after dark.",
    PROMPT_PREFIX + "a botanist invited to stay at an old estate whose gardens have grown wild.",
    PROMPT_PREFIX + "a newly hired tutor arriving at a mansion where all the curtains are drawn.",
   
    # ============================================================
    # 4) Villages / harbors / remote towns
    # ============================================================
    PROMPT_PREFIX + "a traveler reaching a fishing village after sundown, only to find the harbor unnaturally still.",
    PROMPT_PREFIX + "a stranger walking into a hill village where every window is already shuttered.",
    PROMPT_PREFIX + "a bookseller arriving in a small town whose innkeeper insists he leave before morning.",
    PROMPT_PREFIX + "a woman entering a market square at dusk just as the church bell rings an extra time.",
    PROMPT_PREFIX + "a merchant arriving at a coastal town where the fog has swallowed the lighthouse.",
   
    # ============================================================
    # 5) Churches / chapels / ruins / cemeteries
    # ============================================================
    PROMPT_PREFIX + "a traveler stopping beside a ruined chapel when the road disappears in fog.",
    PROMPT_PREFIX + "a young priest arriving at a parish where the previous vicar vanished without explanation.",
    PROMPT_PREFIX + "a gravedigger being called back to the cemetery after midnight by a voice he recognizes.",
    PROMPT_PREFIX + "a woman taking shelter in the porch of an abandoned church during heavy rain.",
    PROMPT_PREFIX + "a scholar entering a monastery library that should have been locked for the night.",
 
    # ============================================================
    # 6) Moors / marshes / storms / wild places
    # ============================================================
    PROMPT_PREFIX + "a rider crossing the moor at night toward a single light in the distance.",
    PROMPT_PREFIX + "a woman lost in marshland and following a lantern she cannot quite trust.",
    PROMPT_PREFIX + "a traveler seeking shelter from a storm in a house that stands alone on the heath.",
    PROMPT_PREFIX + "a ferryman bringing the last passenger across a black river after the moon has gone in.",
    PROMPT_PREFIX + "a hunter finding an occupied cabin deep in the forest where none should stand.",
 
    # ============================================================
    # 7) Letters / deliveries / errands / objects
    # ============================================================
    PROMPT_PREFIX + "a messenger delivering a sealed letter to an inn whose sign has fallen down.",
    PROMPT_PREFIX + "a widow traveling to identify a trunk left behind by a relative she barely knew.",
    PROMPT_PREFIX + "a student sent to retrieve a package from a house where the occupants deny expecting him.",
    PROMPT_PREFIX + "a traveler carrying a key with no label to a town that should not exist on the route.",
    PROMPT_PREFIX + "a young clerk ordered to spend the night in a hotel before making a delivery at dawn.",
 
    # ============================================================
    # 8) Encounters / hosts / guides / strangers
    # ============================================================
    PROMPT_PREFIX + "a traveler sharing an inn common room with a single silent guest.",
    PROMPT_PREFIX + "a woman being greeted at the station by someone who already knows her name.",
    PROMPT_PREFIX + "a man arriving at a boarding house where the landlady seems disappointed to see him alone.",
    PROMPT_PREFIX + "a doctor meeting a child on the road who offers to lead him to the patient's house.",
    PROMPT_PREFIX + "a musician taking shelter in a manor where the host never appears at the table.",

    # ============================================================
    # 9) Urban gothic / city thresholds / after-hours places
    # ============================================================
    PROMPT_PREFIX + "a man arriving at a narrow boarding house in an old city quarter after midnight.",
    PROMPT_PREFIX + "a woman stepping into a lamplit alley to follow directions written on the back of a receipt.",
    PROMPT_PREFIX + "a clerk reaching a hotel near the river where the night porter refuses to meet his eyes.",
    PROMPT_PREFIX + "a journalist entering an empty theater after hours to keep an appointment.",
    PROMPT_PREFIX + "a student renting a room in a decaying townhouse beside a shuttered apothecary.",
  
    # ============================================================
    # 10) Miscellaneous gothic-compatible openings
    # ============================================================
    PROMPT_PREFIX + "a collector attending an estate auction and recognizing one item that should not be there.",
    PROMPT_PREFIX + "a woman returning to the island where her sister disappeared years ago.",
    PROMPT_PREFIX + "a watchmaker summoned to repair a clock in a house where time is kept strangely.",
    PROMPT_PREFIX + "a traveler invited to dine at an inn despite never sending word ahead.",
    PROMPT_PREFIX + "a mapmaker arriving in a town that appears on no current chart.",
 ]

assert len(EXPERIMENT_PROMPTS) == 50