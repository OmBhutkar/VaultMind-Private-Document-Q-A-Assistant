"""
A multilingual retrieval benchmark: OCR-style documents in Hindi, Marathi,
Tamil, Bengali, Telugu and English, and questions whose correct document is
known.

It's built like a real personal vault — several documents of the same kind
in the same language (three Hindi insurance policies, two prescriptions and
a lab report, two utility bills...), sharing field names ("पॉलिसी संख्या",
"समाप्ति तिथि", "भुगतान की अंतिम तिथि") and even the same person's name.
So a question can only be answered by matching what's specific about it, not
one lucky keyword. Many questions also use a different form of a word than
the document ("पॉलिसियों" vs "पॉलिसी", "भाडेकरूचे" vs "भाडेकरू") or a
different word for the same thing ("गाड़ी" vs "वाहन", "बीमारी" vs "निदान").

Used by indicbert/evaluate.py and the demo notebook to measure — not
assume — what each retrieval signal (e5, keywords, IndicBERT) adds.
"""

DOCUMENTS = [
    # --- Hindi -------------------------------------------------------------
    ("hi_health_ins", "Insurance", "स्वास्थ्य_बीमा.pdf",
     "स्वास्थ्य बीमा पॉलिसी\nपॉलिसी संख्या: HI-2026-7788\nबीमाधारक का नाम: राम कुमार शर्मा\n"
     "वार्षिक प्रीमियम: ₹ 12,500\nपॉलिसी की समाप्ति तिथि: 31-03-2027\n"
     "इस पॉलिसी में अस्पताल में भर्ती होने का खर्च शामिल है।"),
    ("hi_car_ins", "Insurance", "वाहन_बीमा.pdf",
     "वाहन बीमा पॉलिसी\nपॉलिसी संख्या: VH-2025-4411\nबीमाधारक: सुरेश यादव\n"
     "वाहन संख्या: UP 32 AB 1234\nवाहन का मॉडल: मारुति स्विफ्ट\nपॉलिसी की समाप्ति तिथि: 14-08-2026"),
    ("hi_life_ins", "Insurance", "जीवन_बीमा.pdf",
     "जीवन बीमा पॉलिसी\nपॉलिसी संख्या: LI-7788-0099\nबीमित व्यक्ति: राम कुमार शर्मा\n"
     "बीमित राशि: ₹ 10,00,000\nनामांकित व्यक्ति: गीता शर्मा\nमासिक प्रीमियम: ₹ 2,150"),
    ("hi_fever_rx", "Medical", "पर्चा.jpg",
     "डॉ. अनीता वर्मा, जनरल फिजिशियन\nमरीज़ का नाम: सीता देवी\nउम्र: 45 वर्ष\n"
     "निदान: वायरल बुखार\nदवा: पैरासिटामोल 500 मिलीग्राम, दिन में दो बार, पाँच दिन तक\n"
     "अगली जाँच: 10 दिन बाद"),
    ("hi_diabetes_rx", "Medical", "पर्चा_मधुमेह.jpg",
     "डॉ. राजेश गुप्ता, मधुमेह विशेषज्ञ\nमरीज़ का नाम: मोहन लाल\nउम्र: 62 वर्ष\n"
     "निदान: टाइप 2 मधुमेह\nदवा: मेटफॉर्मिन 500 मिलीग्राम, सुबह और रात खाने के बाद\n"
     "परहेज़: मीठा और तला हुआ भोजन"),
    ("hi_lab", "Medical", "रक्त_जाँच.pdf",
     "रक्त जाँच रिपोर्ट\nमरीज़: सीता देवी\nहीमोग्लोबिन: 11.2 ग्राम/डीएल\n"
     "खाली पेट शुगर: 96 मिग्रा/डीएल\nप्लेटलेट्स: 2.1 लाख\nरिपोर्ट दिनांक: 02-09-2026"),
    ("hi_power_bill", "Other", "बिजली_बिल.pdf",
     "बिजली बिल\nउपभोक्ता संख्या: 5566778899\nउपभोक्ता का नाम: राम कुमार शर्मा\n"
     "बिल राशि: ₹ 1,845\nभुगतान की अंतिम तिथि: 20-10-2026"),
    ("hi_water_bill", "Other", "पानी_बिल.pdf",
     "जल कर बिल\nकनेक्शन संख्या: WB-33221\nउपभोक्ता: राम कुमार शर्मा\nबिल राशि: ₹ 640\n"
     "भुगतान की अंतिम तिथि: 05-11-2026"),
    ("hi_bank", "Bank", "बैंक_खाता.pdf",
     "बैंक खाता विवरण\nखाता संख्या: 30012345678\nखाताधारक: राम कुमार शर्मा\n"
     "शाखा: लखनऊ मुख्य शाखा\nशेष राशि: ₹ 72,300"),
    ("hi_school", "Education", "प्रमाण_पत्र.jpg",
     "विद्यालय प्रमाण पत्र\nछात्र का नाम: अर्जुन सिंह\nकक्षा: दसवीं\n"
     "प्राप्त अंक: 480 / 500\nपरिणाम: उत्तीर्ण"),
    # --- Marathi -------------------------------------------------------------
    ("mr_sale_deed", "Property", "खरेदीखत.pdf",
     "खरेदीखत\nमालमत्तेचा पत्ता: प्लॉट क्रमांक 42, कोथरूड, पुणे\nखरेदीदार: सुनील पाटील\n"
     "विक्रेता: मीना जोशी\nव्यवहाराची रक्कम: ₹ 45,00,000\nनोंदणी दिनांक: 15-06-2025"),
    ("mr_rent", "Property", "भाडेकरार.pdf",
     "भाडेकरार\nघरमालक: मीना जोशी\nभाडेकरू: सुनील पाटील\nमासिक भाडे: ₹ 18,000\n"
     "अनामत रक्कम: ₹ 50,000\nकराराचा कालावधी: 11 महिने"),
    # --- Tamil ---------------------------------------------------------------
    ("ta_bank", "Bank", "வங்கி_அறிக்கை.pdf",
     "வங்கி கணக்கு அறிக்கை\nகணக்கு எண்: 00123456789\nகணக்கு வைத்திருப்பவர்: முருகன் செல்வம்\n"
     "கிளை: சென்னை அண்ணா நகர்\nIFSC குறியீடு: SBIN0001234\nஇறுதி இருப்பு: ₹ 58,240"),
    ("ta_health_ins", "Insurance", "காப்பீடு.pdf",
     "மருத்துவ காப்பீட்டு பாலிசி\nபாலிசி எண்: TN-HL-5566\nகாப்பீட்டுதாரர்: முருகன் செல்வம்\n"
     "காப்பீட்டுத் தொகை: ₹ 5,00,000\nகாலாவதி தேதி: 30-06-2027"),
    # --- Bengali -------------------------------------------------------------
    ("bn_marksheet", "Education", "মার্কশিট.jpg",
     "মাধ্যমিক পরীক্ষার মার্কশিট\nছাত্রের নাম: অনিক রায়\nরোল নম্বর: 1234567\n"
     "মোট নম্বর: 612 / 700\nফলাফল: প্রথম বিভাগ\nবিদ্যালয়: কলকাতা হাই স্কুল"),
    ("bn_bank", "Bank", "ব্যাংক.pdf",
     "ব্যাংক অ্যাকাউন্টের বিবরণ\nঅ্যাকাউন্ট নম্বর: 00987654321\nঅ্যাকাউন্টধারী: অনিক রায়\n"
     "শাখা: কলকাতা পার্ক স্ট্রিট\nবর্তমান ব্যালেন্স: ₹ 24,500"),
    # --- Telugu --------------------------------------------------------------
    ("te_warranty", "Warranty", "వారంటీ.pdf",
     "వారంటీ కార్డు\nఉత్పత్తి: శామ్‌సంగ్ రిఫ్రిజిరేటర్\nసీరియల్ నంబర్: SR-998877\n"
     "కొనుగోలు తేదీ: 05-01-2026\nవారంటీ గడువు: 2 సంవత్సరాలు"),
    # --- English -------------------------------------------------------------
    ("en_car_ins", "Insurance", "car_insurance.pdf",
     "Private Car Package Policy\nPolicy Number: MSI/MOT/2026/220987\nPolicy Holder: Om Bhutkar\n"
     "Registration Number: MH 12 QR 4488\nExpiry Date: 09-Feb-2027\nPremium: Rs. 14,780"),
]

# (question, id of the document that answers it, what the question tests)
QUESTIONS = [
    # Hindi — same-type documents compete
    ("स्वास्थ्य बीमा पॉलिसी की संख्या क्या है?", "hi_health_ins", "Hindi"),
    ("स्वास्थ्य बीमा की पॉलिसियों की समाप्ति तिथि क्या है?", "hi_health_ins", "Hindi, inflected word"),
    ("स्वास्थ्य बीमे का वार्षिक प्रीमियम कितना है?", "hi_health_ins", "Hindi, inflected word"),
    ("वाहन बीमा पॉलिसी कब समाप्त होगी?", "hi_car_ins", "Hindi"),
    ("मेरी गाड़ी का नंबर क्या है?", "hi_car_ins", "Hindi, different word"),
    ("जीवन बीमा में नामांकित व्यक्ति कौन है?", "hi_life_ins", "Hindi"),
    ("जीवन बीमा का मासिक प्रीमियम कितना है?", "hi_life_ins", "Hindi"),
    ("बीमित राशि कितनी है?", "hi_life_ins", "Hindi"),
    ("सीता देवी को कौन सी दवा दी गई?", "hi_fever_rx", "Hindi"),
    ("डॉक्टर अनीता वर्मा ने क्या निदान किया?", "hi_fever_rx", "Hindi"),
    ("मोहन लाल को कौन सी बीमारी है?", "hi_diabetes_rx", "Hindi, different word"),
    ("मधुमेह के मरीज़ को क्या परहेज़ करना है?", "hi_diabetes_rx", "Hindi"),
    ("सीता देवी का हीमोग्लोबिन कितना है?", "hi_lab", "Hindi"),
    ("बिजली के बिल की राशि कितनी है?", "hi_power_bill", "Hindi"),
    ("बिजली बिल का भुगतान कब तक करना है?", "hi_power_bill", "Hindi"),
    ("पानी के बिल का भुगतान कब तक करना है?", "hi_water_bill", "Hindi, different word"),
    ("मेरे खाते में कितनी शेष राशि है?", "hi_bank", "Hindi, inflected word"),
    ("खाताधारक की शाखा कौन सी है?", "hi_bank", "Hindi"),
    ("अर्जुन को कितने अंक मिले?", "hi_school", "Hindi"),
    ("छात्रों का परिणाम क्या रहा?", "hi_school", "Hindi, inflected word"),
    # Marathi
    ("मालमत्तेचा पत्ता काय आहे?", "mr_sale_deed", "Marathi"),
    ("खरेदीदाराचे नाव काय आहे?", "mr_sale_deed", "Marathi, inflected word"),
    ("व्यवहाराची रक्कम किती आहे?", "mr_sale_deed", "Marathi"),
    ("मासिक भाडे किती आहे?", "mr_rent", "Marathi"),
    ("भाडेकरूचे नाव काय आहे?", "mr_rent", "Marathi, inflected word"),
    # Tamil
    ("என் கணக்கு எண் என்ன?", "ta_bank", "Tamil"),
    ("கணக்கின் இறுதி இருப்பு எவ்வளவு?", "ta_bank", "Tamil, inflected word"),
    ("மருத்துவ காப்பீட்டு தொகை எவ்வளவு?", "ta_health_ins", "Tamil"),
    ("பாலிசி எப்போது காலாவதியாகும்?", "ta_health_ins", "Tamil, inflected word"),
    # Bengali
    ("অনিকের মোট নম্বর কত?", "bn_marksheet", "Bengali, inflected word"),
    ("পরীক্ষার ফলাফল কী?", "bn_marksheet", "Bengali"),
    ("অনিকের অ্যাকাউন্টে কত টাকা আছে?", "bn_bank", "Bengali, inflected word"),
    ("ব্যাংকের শাখা কোথায়?", "bn_bank", "Bengali, inflected word"),
    # Telugu
    ("వారంటీ గడువు ఎంత?", "te_warranty", "Telugu"),
    ("ఫ్రిజ్ సీరియల్ నంబర్ ఏమిటి?", "te_warranty", "Telugu, different word"),
    # English questions about Indian-language documents, and one English one
    ("What medicine was prescribed to Sita Devi?", "hi_fever_rx", "English -> Hindi"),
    ("Who is the nominee in the life insurance?", "hi_life_ins", "English -> Hindi"),
    ("What is the address of the property in Pune?", "mr_sale_deed", "English -> Marathi"),
    ("What is the monthly rent?", "mr_rent", "English -> Marathi"),
    ("What was Anik's total score in the exam?", "bn_marksheet", "English -> Bengali"),
    ("What is the IFSC code?", "ta_bank", "English -> Tamil"),
    ("What is my vehicle registration number?", "en_car_ins", "English"),
]


def chunks() -> list[dict]:
    """DOCUMENTS as the chunk dicts the app's retrieval functions expect."""
    return [{"chunk_id": doc_id, "document_id": doc_id, "category": category,
             "filename": filename, "page_number": 1, "text": text}
            for doc_id, category, filename, text in DOCUMENTS]
