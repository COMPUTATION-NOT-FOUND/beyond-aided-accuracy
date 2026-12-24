package pk.roshni.core.phrase

/**
 * Every sentence the app can say.
 *
 * The speaker takes a [Phrase] and its slot values, never a free string, so the
 * catalogue is the only source of spoken text. Slots are written as {name} in the
 * Urdu template. Every phrase is at most eight words unless [longForm] is true,
 * which is reserved for date read backs and the help the user asks for,
 *
 * The Urdu is a draft by a non native writer. Each line needs native speaker sign
 * off before the pilot, recorded in docs/DECISIONS.md. Transliteration and gloss are
 * for reviewers who do not read the script.
 */
enum class Phrase(
    val urdu: String,
    val transliteration: String,
    val gloss: String,
    val longForm: Boolean = false,
) {
    READY(
        "تیار ہوں، مدد کے لیے بٹن دبائے رکھیں",
        "tayyar hoon, madad ke liye button dabaye rakhein",
        "Ready, hold a button for help",
    ),
    NOT_SURE_TRY_AGAIN(
        "پکا پتا نہیں، دوبارہ کریں",
        "pakka pata nahin, dobara karein",
        "Not sure, try again",
    ),

    /** Said when the user stops a capture that is still running. */
    CANCELLED("روک دیا", "rok diya", "Stopped"),
    FEATURE_UNAVAILABLE(
        "یہ ابھی کام نہیں کرتا",
        "yeh abhi kaam nahin karta",
        "This does not work yet",
    ),

    NOTE_IS("یہ {amount} روپے کا نوٹ ہے", "yeh {amount} rupay ka note hai", "This is a {amount} rupee note"),
    NOTES_TOTAL(
        "{count} نوٹ نظر آئے، {amounts}، کل {total} روپے",
        "{count} note nazar aaye, {amounts}, kul {total} rupay",
        "I can see {count} notes, {amounts}, total {total} rupees",
    ),
    NOTES_SOME(
        "{amounts}، {count} نوٹ سمجھ نہیں آیا، الگ کریں",
        "{amounts}, {count} note samajh nahin aaya, alag karein",
        "{amounts}, {count} more I cannot tell, spread the notes apart",
    ),
    NOTES_SPREAD(
        "پتا نہیں چلا، نوٹ الگ الگ رکھیں",
        "pata nahin chala, note alag alag rakhein",
        "Not sure, spread the notes apart",
    ),

    /** The whole picture was not sure, and its halves read as different notes. */
    NOTES_SEVERAL(
        "کئی نوٹ ہیں، الگ الگ دکھائیں",
        "kai note hain, alag alag dikhayein",
        "Several notes, show them one at a time",
    ),

    /** The whole picture was not sure, but part of it reads as a note. */
    NOTE_ONE_ONLY(
        "پکا پتا نہیں، ایک نوٹ دکھائیں",
        "pakka pata nahin, aik note dikhayein",
        "Not sure, show one note only",
    ),

    PRODUCT_IS("یہ {name} ہے", "yeh {name} hai", "This is {name}"),
    PRODUCT_MAYBE("شاید یہ {name} ہے", "shayad yeh {name} hai", "This might be {name}"),
    PRODUCT_UNKNOWN(
        "یہ چیز سمجھ نہیں آئی",
        "yeh cheez samajh nahin aayi",
        "I could not recognise this item",
    ),
    PERSON_AHEAD(
        "سامنے کوئی بندہ ہے",
        "saamne koi banda hai",
        "Someone is in front",
    ),

    EXPLORE_ITEMS("{items}", "{items}", "{items}", longForm = true),
    EXPLORE_ONE("{place} {distance} {name} ہے", "{place} {distance} {name} hai", "{name} {place}, {distance}"),
    EXPLORE_ONE_MAYBE(
        "شاید {place} {distance} {name} ہے",
        "shayad {place} {distance} {name} hai",
        "Maybe {name} {place}, {distance}",
    ),
    EXPLORE_NOTHING(
        "آس پاس کچھ سمجھ نہیں آیا",
        "aas paas kuch samajh nahin aaya",
        "I could not recognise anything around you",
    ),
    EXPLORE_NOTHING_AT(
        "{place} کچھ سمجھ نہیں آیا",
        "{place} kuch samajh nahin aaya",
        "I could not recognise anything {place}",
    ),

    DATE_READS(
        "تاریخ {date} ہے، مطلب {relative}",
        "tareekh {date} hai, matlab {relative}",
        "The date is {date}, that is {relative}",
        longForm = true,
    ),
    DATE_TWO_READINGS(
        "تاریخ {first} یا {second} ہو سکتی ہے",
        "tareekh {first} ya {second} ho sakti hai",
        "The date could be {first} or {second}",
        longForm = true,
    ),
    NO_DATE("تاریخ نہیں ملی", "tareekh nahin mili", "I could not find a date"),
    TURN_PACK(
        "پیکٹ آہستہ آہستہ گھمائیں",
        "packet aahista aahista ghumaein",
        "Turn the pack slowly",
    ),
    DATES_BOTH(
        "بنا {made} کو، ایکسپائری {date}، مطلب {relative}",
        "bana {made} ko, expiry {date}, matlab {relative}",
        "Made {made}, expiry {date}, that is {relative}",
        longForm = true,
    ),
    PRODUCT_DATES_BOTH(
        "{name}، بنا {made} کو، ایکسپائری {date}، مطلب {relative}",
        "{name}, bana {made} ko, expiry {date}, matlab {relative}",
        "{name}, made {made}, expiry {date}, that is {relative}",
        longForm = true,
    ),
    PRODUCT_TURN(
        "{name}، پیکٹ آہستہ آہستہ گھمائیں",
        "{name}, packet aahista aahista ghumaein",
        "{name}, turn the pack slowly",
    ),
    PRODUCT_DATE(
        "{name}، ایکسپائری {date}، مطلب {relative}",
        "{name}, expiry {date}, matlab {relative}",
        "{name}, expiry {date}, that is {relative}",
        longForm = true,
    ),
    DATE_THEN_TEXT(
        "تاریخ {date}، لکھا ہے {text}",
        "tareekh {date}, likha hai {text}",
        "The date reads {date}, it says {text}",
        longForm = true,
    ),

    DATE_THEN_TEXT_MORE(
        "تاریخ {date}، لکھا ہے {text}، {count} حصے باقی ہیں",
        "tareekh {date}, likha hai {text}, {count} hisse baqi hain",
        "The date reads {date}, it says {text}, {count} parts left",
        longForm = true,
    ),

    TEXT_READS("لکھا ہے {text}", "likha hai {text}", "It says {text}"),
    TEXT_READS_MORE(
        "لکھا ہے {text}، {count} حصے باقی ہیں",
        "likha hai {text}, {count} hisse baqi hain",
        "It says {text}, {count} parts left",
        longForm = true,
    ),

    // A long page starts with its summary. Next then goes to part one.
    SUMMARY_READS(
        "خلاصہ: {text}، کل {count} حصے ہیں",
        "khulasa: {text}, kul {count} hisse hain",
        "In short: {text}, {count} parts in all",
        longForm = true,
    ),
    DATE_THEN_SUMMARY(
        "تاریخ {date}، خلاصہ: {text}، کل {count} حصے ہیں",
        "tareekh {date}, khulasa: {text}, kul {count} hisse hain",
        "The date reads {date}, in short: {text}, {count} parts in all",
        longForm = true,
    ),

    // Only the words. The part number in front was heard as part of the label.
    PART_READS("{text}", "{text}", "{text}", longForm = true),
    READ_FINISHED("بس اتنا ہی لکھا ہے", "bas itna hi likha hai", "That is all it says"),
    NEXT_PART("اگلا حصہ", "agla hissa", "Next part"),
    NEW_PHOTO("نئی تصویر", "nayi tasveer", "New photo"),
    NO_TEXT(
        "کچھ لکھا ہوا نہیں ملا",
        "kuch likha hua nahin mila",
        "No writing found",
    ),

    GUIDE_CLOSER(
        "تھوڑا قریب کریں",
        "thora qareeb karein",
        "Bring it a little closer",
    ),
    GUIDE_TOO_DARK(
        "اندھیرا ہے",
        "andhera hai",
        "It is dark",
    ),
    GUIDE_GLARE(
        "چمک پڑ رہی ہے، فون تھوڑا ٹیڑھا کریں",
        "chamak par rahi hai, phone thora terha karein",
        "Too much shine, tilt the phone a little",
    ),
    GUIDE_BLUR(
        "ہاتھ نہ ہلائیں",
        "haath na hilaein",
        "Keep your hand still",
    ),
    GUIDE_EMPTY("سامنے کچھ نہیں ہے", "saamne kuch nahin hai", "Nothing in front"),

    FIND_LOOKING("{name} ڈھونڈ رہا ہوں", "{name} dhoond raha hoon", "Looking for {name}"),
    FIND_FOUND("مل گیا", "mil gaya", "Found it"),
    FIND_NOT_IN_VIEW("نظر نہیں آ رہا", "nazar nahin aa raha", "Not in view"),
    FIND_STOPPED("بند", "band", "Stopped"),

    /** Final plan condition A. Spoken where condition B gives the capture vibration. */
    STATUS_LOOKING("دیکھ رہا ہوں", "dekh raha hoon", "Looking"),

    /** Testing mode, offered in Settings for the expert profile only. */
    TESTING_ON("ٹیسٹنگ آن ہے", "testing on hai", "Testing on"),
    TESTING_OFF("ٹیسٹنگ بند ہے", "testing band hai", "Testing off"),
    TESTING_EXPORT("ڈیٹا فولڈر کھولیں", "data folder kholein", "Open data folder"),
    TESTING_SAVED("{count} تصویریں سیو ہو گئیں", "{count} tasveerein save ho gayin", "{count} captures saved"),

    /** The export failed. The data stays on the phone for another try. */
    TESTING_SAVE_FAILED(
        "سیو نہیں ہو سکا، دوبارہ کریں",
        "save nahin ho saka, dobara karein",
        "Could not save, try again",
    ),

    /** The participant number testing data is filed under. */
    TESTING_PARTICIPANT("بندہ نمبر {number}", "banda number {number}", "Participant {number}"),
    TESTING_PARTICIPANT_LABEL("بندہ نمبر", "banda number", "Participant"),

    /** One participant back, and where the shared folder is when no file app opens. */
    TESTING_PARTICIPANT_BACK("پچھلا بندہ", "pichhla banda", "Previous participant"),
    TESTING_FOLDER_HINT(
        "ڈاؤن لوڈ میں روشنی اسٹڈی فولڈر دیکھیں",
        "download mein roshni study folder dekhein",
        "Look in Download, Roshni study",
    ),

    /** The frame check, one soft tick when something comes into the frame. */
    AIM_CHECK_ON("فریم چیک آن ہے", "frame check on hai", "Frame check on"),
    AIM_CHECK_OFF("فریم چیک بند ہے", "frame check band hai", "Frame check off"),

    /** Drafts, waiting for native sign off as in */
    GLARE_ON("چمک کی وارننگ آن ہے", "chamak ki warning on hai", "Shine warning on"),
    GLARE_OFF("چمک کی وارننگ بند ہے", "chamak ki warning band hai", "Shine warning off"),

    HELP_EXPLORE(
        "فون سامنے رکھیں۔ بائیں، سامنے یا دائیں دبائیں، یا سب کچھ بتاؤ دبائیں۔ $CONTROLS_UR",
        "phone saamne rakhein. baaein, saamne ya daaein dabaein, ya sab kuch batao dabaein. $CONTROLS_TR",
        "Hold the phone out. Press left, ahead or right, or describe all. $CONTROLS_EN",
        longForm = true,
    ),
    HELP_NOTE(
        "نوٹ سیدھا رکھیں، فون ایک بالشت اوپر۔ کئی نوٹ ہوں تو الگ الگ رکھیں۔ $CONTROLS_UR",
        "note seedha rakhein, phone aik baalisht oopar. kai note hon to alag alag rakhein. $CONTROLS_TR",
        "Hold the note flat, the phone a hand span above. Lay several notes out apart. $CONTROLS_EN",
        longForm = true,
    ),
    HELP_PRODUCT(
        "چیز سامنے رکھیں، فون ایک بالشت دور۔ $CONTROLS_UR",
        "cheez saamne rakhein, phone aik baalisht door. $CONTROLS_TR",
        "Hold the item in front, a hand span away. $CONTROLS_EN",
        longForm = true,
    ),
    HELP_EXPIRY(
        "پیکٹ آہستہ آہستہ گھمائیں، ایکسپائری ملی تو بتاؤں گا۔ $CONTROLS_UR",
        "packet aahista aahista ghumaein, expiry mili to bataoon ga. $CONTROLS_TR",
        "Turn the pack slowly, I will say the expiry when I find it. $CONTROLS_EN",
        longForm = true,
    ),
    HELP_READ(
        "فون لکھے ہوئے کے اوپر سیدھا رکھیں۔ " +
            "لمبا لکھا ہو تو آواز کم والا بٹن اگلا حصہ، آواز زیادہ والا بٹن دوبارہ سنائے۔ $CONTROLS_UR",
        "phone likhe hue ke oopar seedha rakhein. " +
            "lamba likha ho to awaaz kam wala button agla hissa, awaaz zyada wala button dobara sunaye. $CONTROLS_TR",
        "Hold the phone straight above the writing. " +
            "On a long page, volume down is the next part, volume up says it again. $CONTROLS_EN",
        longForm = true,
    ),
    HELP_FIND(
        "فون آہستہ دائیں بائیں گھمائیں۔ $CONTROLS_UR",
        "phone aahista daaein baaein ghumaein. $CONTROLS_TR",
        "Sweep the phone slowly left and right. $CONTROLS_EN",
        longForm = true,
    ),

    // Screens and buttons, spoken on the first tap and when a screen opens.
    VOLUME_SET("آواز", "awaaz", "Volume"),
    SCREEN_HOME(
        "روشنی، ہوم اسکرین",
        "Roshni, home screen",
        "Roshni, home",
    ),
    PICK_STYLE("روشنی کون چلائے گا؟", "Roshni kaun chalaye ga?", "Who will use Roshni?"),
    PROFILE(
        "کون چلائے گا",
        "kaun chalaye ga",
        "Who uses it",
    ),

    /** The spoken language, Urdu or English. */
    LANGUAGE("زبان", "zabaan", "Language"),
    LANGUAGE_URDU("اردو", "Urdu", "Urdu"),
    LANGUAGE_ENGLISH("انگریزی", "angrezi", "English"),
    STYLE_BLIND(
        "بالکل نظر نہیں آتا",
        "bilkul nazar nahin aata",
        "Cannot see at all",
    ),
    STYLE_PARTIAL(
        "تھوڑا نظر آتا ہے",
        "thora nazar aata hai",
        "Can see a little",
    ),
    STYLE_EXPERT(
        "ٹیسٹ کرنے والا",
        "test karne wala",
        "Tester, with debug details",
    ),
    READ_MENU("پڑھیں", "parhein", "Read"),

    /** Said when the Read screen opens, so it differs from the button name. Draft, needs native sign off. */
    READ_ENTERED("پڑھنے والا حصہ کھل گیا", "parhne wala hissa khul gaya", "Entered reading mode"),
    CONTRAST_ON(
        "تیز رنگ آن",
        "tez rang on",
        "High contrast on",
    ),
    CONTRAST_OFF(
        "تیز رنگ بند",
        "tez rang band",
        "High contrast off",
    ),
    READ_AGAIN("دوبارہ سنیں", "dobara sunein", "Read again"),
    HOW_IT_WORKS_TEXT(
        "روشنی میں دو چیزیں ہیں۔ آس پاس، جو بتاتا ہے بائیں، سامنے اور دائیں کیا ہے۔ " +
            "اور پڑھیں، جس میں نوٹ، چیز اور ایکسپائری، اور لکھا ہوا پڑھنا ہے۔ " +
            "ایکسپائری کے لیے پیکٹ آہستہ آہستہ گھمائیں۔ " +
            "ایک بار دبائیں تو نام سنیں، دوبارہ دبائیں تو کام کرے گا۔ مدد کے لیے بٹن دبائے رکھیں۔ " +
            "آواز کم والا بٹن اگلا، آواز زیادہ والا بٹن چلائے۔ آواز بدلنے کے لیے انہیں دبائے رکھیں۔ " +
            "دونوں ایک ساتھ دبائیں تو ہوم اسکرین پر واپس۔ " +
            "سیٹنگز میں زبان، بولنے کی سپیڈ، وائبریشن اور رنگ بدل سکتے ہیں۔",
        "Roshni mein do cheezein hain. aas paas, jo batata hai baaein, saamne aur daaein kya hai. " +
            "aur parhein, jis mein note, cheez aur expiry, aur likha hua parhna hai. " +
            "expiry ke liye packet aahista aahista ghumaein. " +
            "aik baar dabaein to naam sunein, dobara dabaein to kaam kare ga. madad ke liye button dabaye rakhein. " +
            "awaaz kam wala button agla, awaaz zyada wala button chalaye. " +
            "awaaz badalne ke liye inhein dabaye rakhein. " +
            "dono aik saath dabaein to home screen par wapas. " +
            "settings mein zabaan, bolne ki speed, vibration aur rang badal sakte hain.",
        "Roshni has two parts. Around me says what is left, ahead and right. " +
            "Read has banknote, product and expiry, and text. " +
            "For the expiry, turn the pack slowly. " +
            "Press once to hear a name, press again to use it. Hold a button for help. " +
            "Volume down moves, volume up acts. Hold them to change the volume. " +
            "Press both to go back to the home screen. " +
            "Settings change the language, voice speed, vibration and colours.",
        longForm = true,
    ),
    TARGET_LEFT("بائیں", "baaein", "Left"),
    TARGET_AHEAD("سامنے", "saamne", "Ahead"),
    TARGET_RIGHT("دائیں", "daaein", "Right"),
    TARGET_ALL("سب کچھ بتاؤ", "sab kuch batao", "Describe all"),
    SETTINGS(
        "سیٹنگز",
        "settings",
        "Settings",
    ),
    HOW_IT_WORKS("یہ کیسے کام کرتا ہے", "yeh kaise kaam karta hai", "How it works"),
    CAMERA_UNAVAILABLE(
        "کیمرہ نہیں چل رہا",
        "camera nahin chal raha",
        "The camera is not working",
    ),
    TRY_AGAIN("دوبارہ کریں", "dobara karein", "Try again"),
    OPEN_PHONE_SETTINGS(
        "فون کی سیٹنگز کھولیں",
        "phone ki settings kholein",
        "Open phone settings",
    ),
    VOICE_SPEED("بولنے کی سپیڈ {speed}", "bolne ki speed {speed}", "Voice speed {speed}"),
    VIBRATION_ON(
        "وائبریشن آن",
        "vibration on",
        "Vibration on",
    ),
    VIBRATION_OFF(
        "وائبریشن بند",
        "vibration band",
        "Vibration off",
    ),

    // Draft, waits for native sign off as in
    VIBRATION_TEST(
        "وائبریشن نمبر {number}",
        "vibration number {number}",
        "Vibration type {number}",
    ),

    MODE_EXPLORE("آس پاس", "aas paas", "Around me"),
    MODE_NOTE("نوٹ", "note", "Banknote"),
    MODE_PRODUCT("چیز", "cheez", "Item"),
    MODE_EXPIRY(
        "چیز اور ایکسپائری",
        "cheez aur expiry",
        "Product and expiry",
    ),
    MODE_READ(
        "لکھا ہوا",
        "likha hua",
        "Text",
    ),
    MODE_FIND("ڈھونڈو", "dhoondo", "Find"),
    ;

    /** Slot names in the template, in order of appearance. */
    val slots: List<String> = SLOT.findAll(urdu).map { it.groupValues[1] }.toList()

    /**
     * Fills every slot. Throws if a slot is missing or an unknown one is given. In
     * English mode the gloss is the sentence, with the same slots.
     */
    fun render(args: Map<String, String> = emptyMap()): String {
        require(args.keys == slots.toSet()) { "$name expects slots $slots, got ${args.keys}" }
        val english = Spoken.english
        val filled =
            slots
                .fold(if (english) gloss else urdu) { text, slot -> text.replace("{$slot}", args.getValue(slot)) }
                .replace(DOUBLE_SPACE, " ")
        return if (english) tidyEnglish(filled) else filled
    }

    companion object {
        const val MAX_WORDS = 8
    }
}

// Top level because enum entries are constructed before the companion object exists.
// The closing brace is escaped because Android's ICU regex rejects a bare one that the
// JVM engine accepts. This crashed on a Galaxy A21s on 2026-09-20 after passing every test.
// How the controls work, said after every mode's tip. Constants so the enum can use them.
private const val CONTROLS_UR =
    "ایک بار دبائیں تو نام سنیں، دوبارہ دبائیں تو کام کرے گا۔ " +
        "آواز کم والا بٹن اگلا، آواز زیادہ والا بٹن چلائے۔ " +
        "آواز بدلنے کے لیے انہیں دبائے رکھیں۔ " +
        "ایک لمبی وائبریشن کا مطلب پکا، دو چھوٹی کا مطلب پکا نہیں۔"
private const val CONTROLS_TR =
    "aik baar dabaein to naam sunein, dobara dabaein to kaam kare ga. " +
        "awaaz kam wala button agla, awaaz zyada wala button chalaye. " +
        "awaaz badalne ke liye inhein dabaye rakhein. " +
        "aik lambi vibration ka matlab pakka, do chhoti ka matlab pakka nahin."
private const val CONTROLS_EN =
    "Press once to hear the name, press again to use it. " +
        "Volume down moves to the next, volume up acts. Hold them to change the volume. " +
        "One long buzz means sure, two short ones mean not sure."

// An empty slot, such as a distance the app does not know, leaves no gap.
private val DOUBLE_SPACE = Regex(" {2,}")

private val SLOT = Regex("""\{(\w+)\}""")

// An empty slot in an English sentence leaves a stray comma behind.
private val STRAY_COMMAS = Regex("""( ?,)+""")

private fun tidyEnglish(text: String): String =
    text
        .replace(STRAY_COMMAS, ",")
        .trim(' ', ',')
        .replaceFirstChar { it.uppercase() }
