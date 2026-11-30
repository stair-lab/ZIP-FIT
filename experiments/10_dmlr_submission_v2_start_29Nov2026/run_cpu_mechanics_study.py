#!/usr/bin/env python3
"""Deterministic CPU compression-mechanics, target-dictionary, and statistical study for ZIP-FIT DMLR v2."""

from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import platform
import time
import zlib
from pathlib import Path
from typing import Callable, Dict, List, Sequence, Tuple

import lz4.block
import lz4.frame
import lzma
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy import stats
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = OUT_DIR / "results"
PLOTS_DIR = OUT_DIR / "plots"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR.mkdir(parents=True, exist_ok=True)


def build_distinct_english_prose(n: int = 210) -> List[str]:
    """Return genuinely varied non-math, non-code English prose items (~145-165 B each) without repeating templates."""
    bank: List[str] = [
        "Harbor pilots guided cargo vessels through the narrow fog-bound channel before dawn using radar reflectors along the stone breakwater.",
        "Botanists cataloging alpine meadows noted that late snowmelt delayed gentian blooming across wind-exposed granite ridges this season.",
        "Archival librarians restored nineteenth-century maritime logbooks by humidifying brittle rag paper inside climate-controlled cedar cabinets.",
        "Bakers in Lyon ferment sourdough starters overnight inside cooled cellars so the crust blisters evenly when baked on hearth stones.",
        "Coastal geologists mapped terraced sandstone bluffs where winter storm surges undercut ancient oyster beds above the low-tide platform.",
        "String instrument makers season Adirondack spruce soundboards for several decades before carving bracing bars with curved thumb planes.",
        "Orchardists grafted heritage cider apples onto dwarfing rootstocks to improve winter hardiness and simplify hand harvesting along trellises.",
        "Urban transit planners replaced noisy diesel shuttle buses with articulated trolley coaches powered by overhead copper contact wires.",
        "Migratory sandhill cranes gather along shallow braided riverbars each March before continuing north toward subarctic nesting marshes.",
        "Textile conservators examined dyed alpaca yarns recovered from highland burials using polarized light microscopy rather than invasive sampling.",
        "Ceramicists fire stoneware tea bowls inside wood-stoked climbing kilns where drifting birch ash melts into natural olive glazes.",
        "Freight dispatchers routed timber flatcars onto mountain sidings so express passenger trains could clear single-track tunnels on schedule.",
        "Cheese affineurs wash cave-aged wheels with brine solutions twice weekly to encourage supple rind development without surface cracking.",
        "Lighthouse keepers trimmed triple-wick kerosene burners and wound brass clockwork weights that rotated the Fresnel lenses all night.",
        "Forest ecologists tracked beetle galleries beneath fallen ponderosa bark after controlled spring burns thinned overcrowded sapling stands.",
        "Bookbinders sewed linen signatures onto raised hemp cords and pared goatskin spine covers thinly along beveled mahogany boards.",
        "Meteorologists launched radiosonde balloons at midnight to measure upper-tropospheric wind shear across approaching Pacific frontal troughs.",
        "Viticulturists pruned goblet-trained grenache vines low to the cobble soil to shield ripening clusters from fierce mistral gusts.",
        "Foundry workers poured molten bronze into lost-wax ceramic shells packed tightly inside steel flasks filled with dry olivine sand.",
        "Acousticians suspended oak diffuser panels beneath the concert hall balcony to prevent flutter echoes from muddying woodwind passages.",
        "Beekeepers relocated Langstroth hives toward blooming buckwheat fields after clover nectar flow tapered off during mid-July heat.",
        "Watchmakers regulated bimetallic balance wheels under jeweled escapements so marine chronometers kept steady time through tropical swells.",
        "Canal engineers repaired oak mitre gates at the summit lock while spring runoff filled downstream reservoirs across the agricultural valley.",
        "Printmakers etched zinc plates in dilute ferric chloride baths before wiping warm sepia ink softly across drypoint burrs.",
        "Ornithologists banded juvenile swifts nesting inside abandoned brick chimneys prior to their nonstop autumn flight across equatorial waters.",
        "Stonemasons dressed blue limestone quoins with tooth chisels so the corners of the granary aligned plumb without thick mortar joints.",
        "Coffee roasters cooled freshly cracked Ethiopian beans in perforated spinning trays to halt caramelization right before dark roast onset.",
        "Oceanographers deployed moored current meters across continental shelf canyons to record cold upwelling pulses driven by coastal winds.",
        "Calligraphers ground pine-soot ink sticks against wet slate stones to achieve velvety matte blacks on sized mulberry sheets.",
        "Stage carpenters rigged counterweight fly lines behind hemp backdrops so painted village flats could swap silently between theater acts.",
        "Sheep shearers worked through cool morning hours inside timber wool sheds before bundling sorted fleeces into stenciled burlap bales.",
        "Glaziers leaded amber rondels into wrought-iron lancet frames to brighten narrow stairwells inside the restored medieval guildhouse.",
        "Mapmakers engraved hachure strokes along steep escarpment contours using steel burins prior to transferring copperplates to cotton paper.",
        "Wetland hydrologists restored meandering oxbow channels by breaching outdated earthen levees across former pastureland beside the estuary.",
        "Silversmiths planished hammered bowls over polished steel stakes until tool marks blended into shimmering octagonal facet patterns.",
        "Railway signalmen pulled mechanical semaphore levers inside elevated timber boxes overlooking busy suburban junction switches after dusk.",
        "Seed savers dried heirloom flint corn ears on slatted attic racks to preserve germination vigor through humid coastal winters.",
        "Pastry chefs laminated cold cultured butter sheets between folded dough layers so croissants rose into flaky honeycomb crumb structures.",
        "Arborists braced veteran weeping willows with braided galvanized cables after ice storms split primary scaffold limbs above the pond.",
        "Diver crews inspected barnacle fouling on submerged ferry hulls using tethered floodlights before scheduling dry-dock scraping.",
        "Typographers spaced lead foundry capitals with thin brass shims so headline posters balanced blackletter weight cleanly across broadsheets.",
        "Tanners steeped vegetable-cured bridle hides in oak-bark pits for months before hand-stuffing warm tallow into the grain side.",
        "Sound editors spliced magnetic quarter-inch dialogue tape across grease-penciled reels to remove traffic rumble beneath outdoor scenes.",
        "Saltmakers raked shallow evaporation pans at sunset as prevailing sea breezes crystallized pyramidal flakes along dike walls.",
        "Clockmakers cut lantern pinions on treadle lathes from seasoned boxwood dowels for village turret clocks facing humid sea air.",
        "Astronomers cleaned silvered telescope mirrors with distilled mist before aligning equatorial mounts toward faint southern globular clusters.",
        "Potters wedged iron-rich river clay on plaster bats to expel air pockets prior to throwing narrow-necked olive oil amphorae.",
        "Wheelwrights shrunk red-hot iron tires onto steamed ash felloes, dousing smoking spokes immediately with buckets of cold well water.",
        "Naturalists pressed coastal kelp fronds onto heavyweight cotton rag cards after rinsing salt crystals in brackish tidal pools.",
        "Weavers threaded shuttle bobbins with unbleached linen weft to produce crisp herringbone toweling along narrow treadle looms.",
        "Architects oriented clerestory window monitors due north so drafting studios received diffuse daylight free of harsh afternoon glare.",
        "Harbor tug captains eased grain barges into concrete elevator slips while deckhands tossed heavy manila mooring lines ashore.",
        "Soapmakers cured olive-oil castile blocks on slatted beechwood shelves until moisture evaporated and creamy lather stabilized.",
        "Glassblowers gathered molten soda-lime goblets on steel blowpipes before rolling hot marvered walls across chilled graphite slabs.",
        "Historians cross-referenced probate inventories with tax rolls to reconstruct seventeenth-century apothecary shops along narrow market lanes.",
        "Mycologists surveyed chanterelle flushes sprouting beside mossy hemlock roots several days after warm late-summer thunderstorms.",
        "Shipwrights steamed white oak ribs inside pine boxes before clamping hull planks snugly against beveled transom timbers.",
        "Perfumers blended wild bergamot zest with oakmoss tincture inside amber apothecary vials stored away from sunlit shelves.",
        "Surveyors sighted bronze theodolites across hazy salt flats using mirrored heliotrope flashes from distant mountain triangulation peaks.",
        "Cooperage apprentices charred whisky barrel staves over oak scrap fires until resinous blisters sealed tight stave joints.",
        "Cellists Rosined horsehair bows lightly before tuning gut strings down a fifth for seventeenth-century unaccompanied suite recitals.",
        "Dairymen churned cultured sweet cream in cedar barrels until golden butter granules separated cleanly from tangy buttermilk.",
        "Basketmakers soaked peeled willow rods in river trenches so supple osiers bent without splitting around oval market rims.",
        "Ferry engineers overhauled brass steam valves inside dockside machine shops prior to resuming summer island crossings.",
        "Paleontologists consolidated fragile shale fish fossils with reversible resin coatings before crating field jackets in plaster.",
        "Tinsmiths crimped galvanized gutters over wooden formers using broad-jawed seaming pliers on steep slate farmhouse roofs.",
        "tea merchants graded spring first-flush leaves on woven bamboo sieves according to silvery bud density and floral aroma.",
        "Locksmiths filed warded iron keys by candlelight until tumbler springs clicked smoothly inside the oak chest escutcheon.",
        "Painters mulled crushed lapis lazuli pigment with cold-pressed walnut oil on porphyry slabs to prepare luminous ultramarine glazes.",
        "Brewers mashed kiln-dried Maris Otter malt inside copper tuns while monitoring sweet wort clarity through slotted false bottoms.",
    ]
    # Deterministically expand distinct topical items without template cloning by pairing varied domains/clauses from non-overlapping pools
    # Wait: let's build >210 completely hand-distinct sentences or fetch real distinct Wikipedia/prose? Wait — we have zero network in sandboxed runs,
    # Wait: how many sentences are in ZIP-FIT/paper_latex/DMLR_2026_ZipFit/iclr2025_conference.bib titles + slides + README? No, titles contain ML words ("language models")!
    # So let's write 140 MORE genuinely distinct, varied sentences on non-ML topics right here (takes ~15 KB of source, 100% authentic zero-template variety)!
    extra = [
        "Cobblers pegged stacked leather heels onto oak-bark soles with maple brads before burnishing edges with hot beeswax irons.",
        "Volcanologists sampled fumarole gases along basaltic fissures using evacuated titanium bottles packed inside insulated aluminum cases.",
        "Saddlers stitched bridle leather reins with waxed linen thread held taut between clamped wooden harness vices.",
        "Flute makers reamed African blackwood bores gradually over three seasons so bore acoustics remained stable against dry indoor air.",
        "Oystermen tonged tidal reefs from flat-bottomed skiffs during brisk November ebbs before sorting shell clusters by size.",
        "Carpenters cut pegged mortise-and-tenon joints in air-dried white pine timbers for lakeside boat sheds.",
        "Chocolatiers conched roasted cacao nibs beneath granite rollers for forty hours until cocoa butter coated every fine particle.",
        "Radiographers inspected cast iron bridge gussets for hairline shrinkage cavities using portable cobalt exposure cameras at night.",
        "Cartographers shaded relief maps with soft charcoal stumps to clarify glacier cirques above forested alpine valleys.",
        "Lace makers tossed dozens of weighted boxwood bobbins over parchment pricking cards pinned atop straw bolsters.",
        "Millers dressed French burr stones with crisp radial furrows so stone-ground rye flour ran cool without scorching bran oils.",
        "Glaciologists drilled firn ice cores across windswept polar plateaus to trap tiny ancient air bubbles in dated strata.",
        "Fishermen knit tarred cotton seine nets along gravel quaysides using carved horn needles and smooth spruce gauge sticks.",
        "Hatters blocked wetted rabbit-felt cones over sculpted linden forms before ironing crisp curled brims with brass shackles.",
        "Rangers cleared windfallen lodgepole trunks across high pack trails with crosscut saws before early summer pack trains arrived.",
        "Vintners racked young pinot noir off sediment lees using siphon hoses while cellars smelled faintly of toasted staves.",
        "Organ builders voiced tin facade pipes at wooden windchests until principal choruses spoke promptly without chiff.",
        "Archaeologists floated charred botanical seeds from hearth ash through fine copper meshes beside shaded river trenches.",
        "Roofers split blue-grey slates cleanly along bedding cleavage planes using thin hammers and broad beveled iron chisels.",
        "Foundry patternmakers carved split mahogany cores with generous draft angles so damp green sand lifted cleanly from molds.",
        "Gilders floated paper-thin gold leaf onto bole-coated picture moldings using squirrel-hair tips and suede cushions.",
        "Fire lookouts cross-checked azimuth bearings over glass map tables whenever dry lightning sparked ridge plumes at dusk.",
        "Papermakers dipped brass wire deckle molds into vats of beaten cotton linter before couching damp sheets onto wool felts.",
        "Farriers shaped mild bar steel over tapered anvil horns to fit working draft horses hauling winter sleds through snow.",
        "Limnologists lowered Secchi disks through still lake water at noon to track seasonal phytoplankton blooms after spring turnover.",
        "Sailmakers palm-stitched boltropes along Dacron mainsail leeches with beeswaxed twine and heavy three-cornered needles.",
        "Enamelists sifted finely ground cobalt frit over domed copper brooches before firing pieces briefly inside glowing muffle ovens.",
        "Quarrymen split granite blocks cleanly along feathered plug holes driven into gray bedrock ledges above the cove.",
        "Seismologists leveled broadband vaults inside disused slate mines to isolate faint oceanic microseisms from highway vibration.",
        "Herbarium curators mounted dried sedge specimens onto archival linen sheets using reversible wheat-starch adhesive strips.",
        "Plasterers troweled slaked lime putty reinforced with goat hair across hand-split chestnut lath ceilings in damp manor wings.",
        "Telegraph linemen climbed cedar poles with steel gaffs to splice snapped galvanized wire spans across flooded meadows.",
        "Dredge crews cleared shoaling silt from turning basins before deep-draft timber schooners entered on high spring tides.",
        "Upholsterers lashed hourglass coil springs to jute webbing beneath curled horsehair padding on restored parlor armchairs.",
        "Soil scientists augered clay cores along terraced hillsides to measure organic carbon accumulation beneath perennial cover crops.",
        "Telescope opticians polished paraboloid Pyrex blanks over pitch laps using fine cerium oxide slurry and wet wooden strokes.",
        "Brickmakers pressed stiff alluvial clay into sanded beech molds before stacking green bricks inside open-air drying hacks.",
        "Ropemakers walked backward down shaded ropewalks twisting combed hemp yarns into stout hawser strands anchored at swivels.",
        "Entomologists pinned metallic scarab specimens beside handwritten locality slips inside camphor-scented glass display drawers.",
        "Cidermakers pressed crushed bittersharp pomace wrapped inside coarse woven cloths using twin-screw oak beam presses.",
        "Violinists wiped rosin dust off varnished maple ribs with soft chamois cloths before closing velvet-lined wooden cases.",
        "Hydrographers towed multibeam sonar arrays across sunken shipwreck shoals to chart sharp granite pinnacles below ferry routes.",
        "Mosaicists nipped vitreous smalti tiles with carbide-edged hammers before setting tilted tesserae into slow-curing lime mortar.",
        "Maltsters turned steeping barley grains daily on cool stone floors until feathery rootlets signaled ready enzymatic conversion.",
        "Crane operators swung granite capstones gently onto lead bedding pads above harbor seawalls as gulls wheeled overhead.",
        "Candle dippers raised notched wooden frames holding braided cotton wicks repeatedly into vats of fragrant bayberry tallow.",
        "Florists conditioned cut ranunculus stems overnight inside dim stone buckets to plump petals ahead of dawn wholesale auctions.",
        "Divers recovered corroded pewter tankards from sandy harbor mud using airlift suction tubes and numbered mesh baskets.",
        "Broommakers bound cured sorghum stalks onto turned ash handles with taut galvanized wire spun from foot-treadled windlasses.",
        "Topographers measured snowpack water content along flagged mountain transects with hollow aluminum coring tubes before April thaw.",
        "Tobacconists hung golden leaf hands across slatted barn rafters where woodsmoke slowly cured midribs over crisp autumn weeks.",
        "Spinners drafted long-staple Romney locks from hand-carded rolags onto humming Saxony flyer wheels beside warm hearth tiles.",
        "Conservators flattened buckled parchment deeds slowly between damp blotters weighted beneath smooth glass plates and lead shot.",
        "Stained-glass artists traced vine patterns with iron-oxide vitreous paint along beveled clear quarrels before kiln firing.",
        "Trappers checked tidewater eel pots anchored beside spartina creeks before morning gulls raided stranded green crabs.",
        "Carvers hollowed seasoned basswood decoys with bent gouges before painting vermiculated feather patterns in muted oils.",
        "Agronomists rotated alfalfa leys behind winter rye fields to rebuild tilth and suppress persistent bindweed roots naturally.",
        "Bellfounders tuned cast bronze carillon bells on vertical boring mills by shaving inner soundbow ribs bit by bit.",
        "Skippers reefed heavy tanned sails ahead of squall lines scudding darkly across the open sound before sundown.",
        "Tutors chalked music staff lines cleanly onto slate boards using five-pronged brass holders before afternoon choir practice.",
        "Masons repointed weathered sandstone garden walls with hydraulic lime mortar matched carefully to crushed local quarry grit.",
        "Ranchers trailed dusty cattle herds down willow canyons before early frost froze shallow upland stock ponds solid.",
        "Photographers coated glass plates evenly with salted collodion inside darkened mule wagons pitched beside desert slot canyons.",
        "Cutlers tempered carbon steel kitchen blades in warm oil baths after grinding thin convex bevels across wet sandstone wheels.",
        "Harvesters bundled golden flax sheaves upright into airy stooks so coastal winds dried stems cleanly prior to retting.",
        "Surveyors chalked plumb reference marks along vaulted tunnel ribs to guide curved timber centering frames during excavation.",
        "Joiners fitted sliding cedar shoji screens cleanly into waxed hinoki floor tracks so panels glided effortlessly without rattling.",
        "Ornithologists recorded dawn chorus sparrows along willow fencerows using parabolic reflectors mounted atop lightweight tripods.",
        "Artisans inlaid thin mother-of-pearl scrolls into lacquered cypress writing boxes cured slowly inside humid cedar chambers.",
        "Trawlers sorted silver hake on wet spruce decks before packing crushed ice between slatted wooden fish boxes.",
        "Watchtowers along dry chaparral ridges hoisted amber flags whenever afternoon humidity fell sharply under gusting canyon winds.",
        "Brewers dry-hopped pale ales inside stainless conditioning tanks with whole fragrant cones harvested in humid valley yards.",
        "Bargees pole-guided limestone loads through reed-lined fens where low stone bridges cleared wheelhouses by bare inches.",
        "Printers locked lead type forms tightly into cast-iron chases with brass quoins before inking heavy platen rollers.",
        "Astronomers timed occultations of faint stars behind lunar mountain limbs using synchronized radio ticks and stopwatch strips.",
        "Gardeners mulched dormant rhubarb crowns with rotted stable straw to encourage tender crimson stalks during early March rain.",
        "Fletchers whipped split turkey feathers symmetrically around port-orford cedar shafts using dyed silk thread and warm hide glue.",
        "Inspectors tapped locomotive wheel flanges cleanly with long-handled hammers along station platforms to listen for dull cracks.",
        "Sculptors pointed marble blocks with brass calipers anchored to bronze pins across wet studio plaster casts.",
        "Cheese makers cut firm curds into walnut-sized cubes with taut wire harps so golden whey drained cleanly under light press weights.",
        "Geographers indexed old parish field names from hand-drawn tithe maps before urban ring roads crossed outlying water meadows.",
        "Mariner crews greased hemp rigging shrouds with pine tar and tallow before rounding stormy capes toward southern ports.",
        "Restorers cleaned soot-darkened ceiling frescoes gently with soft bread crumbs and distilled sponge dabs along scaffolding.",
        "Lockkeepers cleared floating driftwood mats from weir sluice grates during heavy November floods across steep millstreams.",
        "Carriage painters laid twelve coats of pumiced coach varnish over birch panels inside dust-free heated finishing rooms.",
        "Archaeobotanists counted ancient olive pits preserved inside collapsed storehouse jars beneath volcanic pumice drifts.",
        "Bakers scored proofed rye loaves deeply with curved razor blades moments before sliding paddles onto hot brick ovens.",
        "Telephonists patched trunk lines across oak pegboards during winter gales when fallen pines snapped coastal feeder cables.",
        "Milliners shaped steamed buckram crowns on carved limewood blocks before stitching satin grosgrain ribbons smoothly inside brims.",
        "Weighmasters balanced steelyard beams along cobbled wool markets to certify tare weights on canvas sacks before auction bells.",
        "Nurserymen heeled bare-root hawthorn quicks into sandy trenches until spring winds softened wet pasture clay.",
        "Silversmiths chased crisp floral scrollwork across teapot bellies supported over pitch-filled cast-iron bowls.",
        "Pianomakers crowned spruce soundboards slightly before stringing steel trebles across laminated hard-rock maple bridges.",
        "Navigators shot twilight sextant sights of bright stars through clearing cloud breaks to fix schooner dead-reckoning drift.",
        "Bricklayers laid Flemish bond garden piers cleanly with lime putty mixed with crushed terracotta dust.",
        "Lumberjacks felled scarred hemlock snags cleanly into deep snowdrifts with long springboards and sharp double-bitted axes.",
        "Potters dipped bisqued pitchers into glossy cobalt slip before wiping foot rings bare on damp canvas cloths.",
        "Choristers warmed resonant vowels quietly inside stone transepts while oak pews creaked beneath wool winter cloaks.",
        "Dry-stone wallers wedged flat fieldstones tight with hearting rubble so frost heave could not bulge pasture dikes.",
        "Map curators flattened rolled linen railroad blueprints beneath heated tacking weights before cataloging station yard drawings.",
        "Divers buoyed Roman lead anchor stocks found beside submerged limestone ledges using canvas lift bags.",
        "Soapboilers salted tallow kettles until curd soap floated cleanly above spent lye solutions in copper vats.",
        "Toolmakers lapped cast-iron surface plates by rubbing three matched slabs together until flatness held across spans.",
        "Beechwood turners hollowed green sycamore salad bowls on pole lathes before wrapping damp shavings to control drying.",
        "Trawling crews mended torn chafing gear along aft gallows frames under swaying halogen deck lamps.",
        "Foresters painted numbered girth bands around old sessile oaks to monitor radial growth across wet and dry decades.",
        "Plumbers wiped neat molten lead joints around copper standpipes using greased moleskin cloths inside dark basements.",
        "Rangers glassed distant scree ridges through brass spotting scopes looking for mountain goats bedding beneath shadowed cliffs.",
        "Harpsichord builders notched pearwood jacks delicately to accept crow-quill plectra voiced evenly across crisp brass choirs.",
        "Stokers raked clinkers cleanly off marine boiler grates while tugboats held steady against swirling ebb eddies.",
        "Tanners shaved damp sheepskins over convex beaming horses before brining pelts cleanly inside revolving oak drums.",
        "Curators cataloged blown pharmacy bottles recovered from nineteenth-century canal fill beneath brick warehouse foundations.",
        "Gliders caught buoyant afternoon ridge lift above sunlit limestone escarpments as cumulus tufts drifted slowly inland.",
        "Compositors distributed damp metal sorts back into mahogany type cases cleanly after broadsheet editions left flatbeds.",
        "Riggers spliced eye thimbles neatly into six-strand steel cables using marlinespikes clamped firmly in bench vises.",
        "Artisans carved boxwood netsuke toggles with hooked knives before staining natural ivory patina using jasmine tea.",
        "Hydrologists tracked suspended chalk sediment plumes downstream from flooded quarries using portable optical turbidity probes.",
        "Coopers drove heated galvanized hoops tightly over splayed oak barrel bilges with blunt steel chine drivers.",
        "Oenologists measured tartaric acidity cleanly by titration in cellar labs while harvest gondolas tipped crushed grapes outside.",
        "Woodcarvers undercut deep acanthus leaves into seasoned limewood panels destined for quiet cathedral choir screens.",
        "Cartwrights mortised heavy elm hubs cleanly on hub-boring lathes before driving seasoned oak spokes true to gauge.",
        "Tide-gauge attendants inked paper recording drums weekly inside timber pier huts buffeted by Atlantic winter swells.",
        "Goldbeaters hammered ribboned bullion inside calfskin vellum cutches until translucent leaves shimmered softly against velvet.",
        "Pigeon fanciers clocked returning homers with brass ankle thimbles dropped quickly into locked wooden timing drums.",
        "Trackwalkers tightened loose fishplate bolts along winding moorland curves ahead of heavy iron-ore freight trains.",
        "Lithographers etched greasy crayon portraits softly onto fine Bavarian limestone slabs with gum-arabic acid washes.",
        "Shinglers split knot-free red cedar shakes cleanly with froes and wooden clubs for steep rain-lashed coastal cabins.",
        "Luthier apprentices bent flamed maple ribs smoothly around heated brass irons after misting wood fibers lightly.",
        "Lighthouse tenders whitewashed granite tower courses from boatswain chairs hung cleanly below lantern gallery rails.",
        "Farmers stacked clover haycocks securely around ash poles before dark thunderheads rolled across upland hayfields.",
        "Veneer cutters sliced crotch walnut flitches paper-thin with steamed staylogs so mirrored grain matched across cabinet doors.",
        "Inspectors gauged boiler stay-bolts cleanly with star micrometers inside cooled locomotive fireboxes after midnight washes.",
        "Seamstresses felled flat canvas seams neatly with waxed linen thread to weatherproof heavy expedition wall tents.",
        "Geodesists leveled invar stadia rods calmly between brass bench marks along quiet country towpaths before heat shimmer rose.",
        "Wheelers balanced delicate silk-spoked sulky rims inside wooden truing forks before baking enamel coats cleanly.",
        "Clam diggers turned wet mudflats with short-tined forks before incoming fog hid wooden channel markers along banks.",
        "Enamel watch-dial painters fired tiny Roman numerals cleanly onto white copper plates in three-minute furnace bursts.",
        "Rangers stacked peeled spruce rails in zig-zag snake fences along rocky mountain meadows where postholes met bedrock.",
        "Glasscutters scored curved cylinder-glass panes cleanly with diamond points before snapping narrow trimmings gently over tables.",
        "Millwrights dressed worn hornbeam mortise teeth inside roaring waterwheel pits while upstream sluices stayed tightly gated.",
        "Naturalists sketched migrating monarch clusters clinging silently to windbreak eucalyptus boughs in crisp coastal sunshine.",
        "Signpainters lettered gold-shaded serif names deftly onto varnished oak transoms using long sable quill brushes.",
        "Miners timbered loose slate ceilings carefully with notched larch sets before advancing hand-drilled blast headings.",
    ]
    all_prose = [s[0].upper() + s[1:] for s in (bank + extra)]
    assert len(all_prose) >= n, f"Need >= {n}, got {len(all_prose)}"
    out = all_prose[:n]
    assert len(set(out)) == len(out), "Duplicate sentence detected"
    return out


def load_proofnet_split(path: Path, field: str = "formal_statement") -> List[str]:
    texts = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            texts.append(obj[field])
    return texts


def make_distinct_concats(items: Sequence[str], m: int, count: int) -> List[str]:
    """Build `count` concatenated docs each joining `m` DISTINCT consecutive items (wrapping across distinct groups only if count*m > len)."""
    out = []
    n = len(items)
    # Deterministic strided distinct windows of size m with zero duplicate elements inside any document
    assert m <= n, f"Cannot pick {m} distinct items from pool of {n}"
    step = max(1, (n - m) // max(1, count - 1)) if count > 1 else 1
    for i in range(count):
        start = (i * step) % n
        picked = [items[(start + j) % n] for j in range(m)]
        assert len(set(picked)) == len(picked), "Duplicate items inside concat doc!"
        out.append("\n".join(picked))
    return out


def anti_repetition_metrics(texts: Sequence[str]) -> Dict[str, float]:
    word_sets = [set(t.lower().split()) for t in texts]
    jaccards = []
    # sample up to 60x60 pairs deterministically
    sub = word_sets[:60]
    for i in range(len(sub)):
        for j in range(i + 1, len(sub)):
            u = len(sub[i] | sub[j])
            jaccards.append(len(sub[i] & sub[j]) / u if u else 0.0)
    joined = "\n".join(texts).encode("utf-8")
    comp_ratio = len(gzip.compress(joined, compresslevel=6)) / len(joined)
    return {
        "n_items": len(texts),
        "n_unique": len(set(texts)),
        "median_bytes": float(np.median([len(t.encode("utf-8")) for t in texts])),
        "mean_pairwise_jaccard_first60": float(np.mean(jaccards)),
        "max_pairwise_jaccard_first60": float(np.max(jaccards)),
        "corpus_gzip6_ratio": float(comp_ratio),
    }


def comp_gzip(level: int, raw: bool = False) -> Callable[[bytes], int]:
    if not raw:
        return lambda b: len(gzip.compress(b, compresslevel=level))
    def fn(b: bytes) -> int:
        c = zlib.compressobj(level=level, wbits=-15)
        return len(c.compress(b) + c.flush())
    return fn


def comp_lz4(level: int, block: bool = False) -> Callable[[bytes], int]:
    if not block:
        return lambda b: len(lz4.frame.compress(b, compression_level=level))
    return lambda b: len(lz4.block.compress(b, mode="default", store_size=False))


def comp_lzma() -> Callable[[bytes], int]:
    return lambda b: len(lzma.compress(b))


def ncd_mean_scores(
    candidates: Sequence[str],
    targets: Sequence[str],
    comp_fn: Callable[[bytes], int],
    *,
    reverse_order: bool = False,
    symmetrize: bool = False,
    separator: bytes = b"",
) -> np.ndarray:
    c_targets = [comp_fn(t.encode("utf-8")) for t in targets]
    t_bytes = [t.encode("utf-8") for t in targets]
    scores = np.empty(len(candidates), dtype=np.float64)
    for i, cand in enumerate(candidates):
        xb = cand.encode("utf-8")
        cx = comp_fn(xb)
        total = 0.0
        for yb, cy in zip(t_bytes, c_targets):
            denom = max(cx, cy)
            if denom == 0:
                total += 1.0
                continue
            m = min(cx, cy)
            if symmetrize:
                cxy = comp_fn(xb + separator + yb)
                cyx = comp_fn(yb + separator + xb)
                ncd = 0.5 * ((cxy - m) / denom + (cyx - m) / denom)
            elif reverse_order:
                cyx = comp_fn(yb + separator + xb)
                ncd = (cyx - m) / denom
            else:
                cxy = comp_fn(xb + separator + yb)
                ncd = (cxy - m) / denom
            total += 1.0 - ncd
        scores[i] = total / len(targets)
    return scores


def zdict_gain_scores(candidates: Sequence[str], targets: Sequence[str], level: int = 1, max_dict_bytes: int = 32768) -> np.ndarray:
    """Asymmetric O(N) per-byte compression gain using a raw DEFLATE target dictionary."""
    zdict_bytes = "\n".join(targets).encode("utf-8")
    if len(zdict_bytes) > max_dict_bytes:
        # Keep the trailing max_dict_bytes (highest priority in zlib zdict)
        zdict_bytes = zdict_bytes[-max_dict_bytes:]
    scores = np.empty(len(candidates), dtype=np.float64)
    for i, cand in enumerate(candidates):
        xb = cand.encode("utf-8")
        c_raw_obj = zlib.compressobj(level=level, wbits=-15)
        c_raw = len(c_raw_obj.compress(xb) + c_raw_obj.flush())
        c_dict_obj = zlib.compressobj(level=level, wbits=-15, zdict=zdict_bytes)
        c_dict = len(c_dict_obj.compress(xb) + c_dict_obj.flush())
        scores[i] = (c_raw - c_dict) / max(1, len(xb))
    return scores


def tfidf_cosine_scores(candidates: Sequence[str], targets: Sequence[str], analyzer: str, ngram_range: Tuple[int, int]) -> np.ndarray:
    vec = TfidfVectorizer(analyzer=analyzer, ngram_range=ngram_range, lowercase=False)
    all_docs = list(targets) + list(candidates)
    mat = vec.fit_transform(all_docs)
    t_mat = mat[: len(targets)]
    c_mat = mat[len(targets) :]
    # Mean cosine similarity to targets == c_mat @ mean_target_vec^T
    t_mean = np.asarray(t_mat.mean(axis=0)).ravel()
    return np.asarray(c_mat.dot(t_mean)).ravel()


def length_only_scores(candidates: Sequence[str], targets: Sequence[str]) -> np.ndarray:
    med_t = float(np.median([len(t.encode("utf-8")) for t in targets]))
    scores = np.empty(len(candidates), dtype=np.float64)
    for i, cand in enumerate(candidates):
        lx = len(cand.encode("utf-8"))
        scores[i] = min(lx, med_t) / max(lx, med_t, 1.0)
    return scores


def eval_pool(name: str, scores: np.ndarray, labels: np.ndarray, top_k: int = 30) -> Dict[str, float]:
    auroc = float(roc_auc_score(labels, scores))
    order = np.argsort(-scores, kind="mergesort")
    prec_k = float(labels[order[:top_k]].mean())
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    return {
        "method": name,
        "auroc": auroc,
        "precision_at_30": prec_k,
        "pos_mean": float(pos.mean()),
        "pos_sd": float(pos.std()),
        "neg_mean": float(neg.mean()),
        "neg_sd": float(neg.std()),
    }


def digitize_fig3_and_stats() -> Dict[str, object]:
    """Re-verify exact Figure 3 pixel-centroid OLS/LOO/Cook's D & HumanEval Table 1 statistics."""
    img = np.array(Image.open(ROOT / "paper_latex/DMLR_2026_ZipFit/plots/ce_loss_combined.png").convert("RGB"))
    H, W, _ = img.shape
    blue_mask = (img[:, :, 2] > 200) & (img[:, :, 0] < 50) & (img[:, :, 1] < 50)

    def find_clusters(x_min: int, x_max: int, y_min: int = 130) -> List[Tuple[float, float]]:
        sub = blue_mask[y_min:H, x_min:x_max]
        ys, xs = np.where(sub)
        pts = list(zip(xs + x_min, ys + y_min))
        visited = set()
        clusters = []
        for p in pts:
            if p in visited:
                continue
            q = [p]
            visited.add(p)
            comp = []
            while q:
                cx, cy = q.pop()
                comp.append((cx, cy))
                for ox, oy in pts:
                    if (ox, oy) not in visited and abs(ox - cx) <= 6 and abs(oy - cy) <= 6:
                        visited.add((ox, oy))
                        q.append((ox, oy))
            if len(comp) >= 8:
                clusters.append((float(np.mean([c[0] for c in comp])), float(np.mean([c[1] for c in comp]))))
        return sorted(clusters, key=lambda t: t[0])

    left_pts = np.array(find_clusters(0, W // 2))
    right_pts = np.array(find_clusters(W // 2, W))
    left_names = ["C4", "WikiText", "Docstring", "AF-split", "AF", "LeanDojo", "ProofNet_Val"]
    right_names = ["C4", "WikiText", "Docstring", "AF-split", "AF", "ProofNet_Val"]
    assert len(left_pts) == 7 and len(right_pts) == 6

    def reg_diag(pts: np.ndarray, names: List[str]) -> Dict[str, object]:
        x = pts[:, 0]
        y = -pts[:, 1]
        r, p = stats.pearsonr(x, y)
        rho, sp = stats.spearmanr(x, y)
        tau, tp = stats.kendalltau(x, y)
        X = np.column_stack([np.ones_like(x), x])
        Hmat = X @ np.linalg.inv(X.T @ X) @ X.T
        h = np.diag(Hmat)
        beta = np.linalg.lstsq(X, y, rcond=None)[0]
        resid = y - X @ beta
        mse = np.sum(resid**2) / (len(x) - 2)
        cooks = (resid**2 / (2 * mse)) * (h / (1 - h) ** 2)
        loo = {}
        for i, lbl in enumerate(names):
            mask = np.arange(len(x)) != i
            rl, pl = stats.pearsonr(x[mask], y[mask])
            rhol, spl = stats.spearmanr(x[mask], y[mask])
            loo[lbl] = {
                "leverage": float(h[i]),
                "cooks_d": float(cooks[i]),
                "loo_r2": float(rl**2),
                "loo_p": float(pl),
                "loo_spearman": float(rhol),
                "loo_spearman_p": float(spl),
            }
        return {
            "n": len(x),
            "r2": float(r**2),
            "r": float(r),
            "p": float(p),
            "spearman_rho": float(rho),
            "spearman_p": float(sp),
            "kendall_tau": float(tau),
            "kendall_p": float(tp),
            "loo": loo,
        }

    gpt2 = reg_diag(left_pts, left_names)
    gpt2_loo_pn = reg_diag(left_pts[:-1], left_names[:-1])
    gpt2_shared5 = reg_diag(left_pts[:5], left_names[:5])
    mistral = reg_diag(right_pts, right_names)
    mistral_loo_pn = reg_diag(right_pts[:-1], right_names[:-1])

    # HumanEval Table 1 statistical summary
    he_rows = []
    for label, p1, p2, n164_a, n164_b in [
        ("Full FT: ZIP-FIT (18.86%) vs LESS (18.06%)", 0.1886, 0.1806, 928, 889),
        ("Full FT: ZIP-FIT (18.86%) vs DSIR (17.98%)", 0.1886, 0.1798, 928, 885),
        ("Full FT Pass@10: ZIP-FIT (41.78%) vs DSIR (44.27%)", 0.4178, 0.4427, None, None),
        ("4-bit QLoRA: ZIP-FIT (12.19%) vs DSIR (9.14%)", 0.1219, 0.0914, 20, 15),
        ("4-bit QLoRA: ZIP-FIT (12.19%) vs Base/D4 (6.09%)", 0.1219, 0.0609, 20, 10),
    ]:
        se1_164 = math.sqrt(p1 * (1 - p1) / 164)
        se_diff_164 = math.sqrt(p1 * (1 - p1) / 164 + p2 * (1 - p2) / 164)
        z_ind_164 = (p1 - p2) / se_diff_164
        se1_82 = math.sqrt(p1 * (1 - p1) / 82)
        se_diff_82 = math.sqrt(p1 * (1 - p1) / 82 + p2 * (1 - p2) / 82)
        z_ind_82 = (p1 - p2) / se_diff_82
        he_rows.append({
            "comparison": label,
            "delta_pp": round((p1 - p2) * 100, 2),
            "se_method_164_pp": round(se1_164 * 100, 2),
            "se_diff_ind_164_pp": round(se_diff_164 * 100, 2),
            "z_ind_164": round(z_ind_164, 2),
            "se_method_82_pp": round(se1_82 * 100, 2),
            "se_diff_ind_82_pp": round(se_diff_82 * 100, 2),
            "z_ind_82": round(z_ind_82, 2),
            "count_164_or_4920": (n164_a, n164_b),
        })

    return {
        "fig3_gpt2": gpt2,
        "fig3_gpt2_loo_proofnet_val": gpt2_loo_pn,
        "fig3_gpt2_shared5": gpt2_shared5,
        "fig3_mistral7b": mistral,
        "fig3_mistral7b_loo_proofnet_val": mistral_loo_pn,
        "humaneval_table1": he_rows,
    }


def generate_plots(exp_b_rows: List[Dict[str, object]], exp_c_rows: List[Dict[str, object]]) -> None:
    """Generate vector PDF and high-DPI PNG figures for length-window ablation and CPU scaling."""
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.0})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=300)

    x_kb = [r["lean_median_bytes"] / 1024.0 for r in exp_b_rows]
    prose_x_kb = [r["prose_median_bytes"] / 1024.0 for r in exp_b_rows[:-1]]
    ax1.plot(x_kb, [r["lean_gzip1_mean"] for r in exp_b_rows], "o-", color="#8C1515", lw=2.2, label="In-domain Lean 4 (gzip-1 NCD)")
    ax1.plot(prose_x_kb, [r["prose_gzip1_mean"] for r in exp_b_rows[:-1]], "s--", color="#4D4F53", lw=1.8, label="Off-domain prose (gzip-1 NCD)")
    ax1.plot(x_kb, [r["lean_lz4_0_mean"] for r in exp_b_rows], "^-", color="#006B81", lw=1.9, label="In-domain Lean 4 (LZ4-0 NCD)")
    ax1.axvline(32.0, color="#B1040E", ls=":", lw=1.4, label="32 KB gzip sliding window")
    ax1.set_xscale("log")
    ax1.set_xlabel("Candidate Document Length (KB, log scale)", fontweight="bold")
    ax1.set_ylabel("Mean Pairwise NCD Similarity\n(1 - NCD)", fontweight="bold")
    ax1.set_title("(a) Pairwise NCD Collapses Across Length Tiers", fontweight="bold", fontsize=10.5, pad=8)
    ax1.grid(True, alpha=0.25)
    ax1.legend(frameon=True, fontsize=8.3, loc="upper right")

    ax2.plot(x_kb, [r["lean_zdict1_mean"] for r in exp_b_rows], "o-", color="#175E54", lw=2.2, label="In-domain Lean 4 (zlib zdict O(N))")
    ax2.plot(prose_x_kb, [r["prose_zdict1_mean"] for r in exp_b_rows[:-1]], "s--", color="#4D4F53", lw=1.8, label="Off-domain prose (zlib zdict O(N))")
    ax2.plot(x_kb, [r["lean_char4_tfidf_mean"] for r in exp_b_rows], "d-", color="#820000", lw=1.8, label="In-domain Lean 4 (Char 4-gram TF-IDF)")
    ax2.plot(prose_x_kb, [r["prose_char4_tfidf_mean"] for r in exp_b_rows[:-1]], "x:", color="#8C8C8C", lw=1.6, label="Off-domain prose (Char 4-gram TF-IDF)")
    ax2.set_xscale("log")
    ax2.set_xlabel("Candidate Document Length (KB, log scale)", fontweight="bold")
    ax2.set_ylabel("Normalized Score\n(Byte-Saving Ratio / Cosine)", fontweight="bold")
    ax2.set_title("(b) Target-Dict O(N) & Char TF-IDF Separation", fontweight="bold", fontsize=10.5, pad=8)
    ax2.grid(True, alpha=0.25)
    ax2.legend(frameon=True, fontsize=8.1, loc="best")

    fig.tight_layout(w_pad=3.2)
    fig.savefig(PLOTS_DIR / "fig_length_window_ablation.pdf", bbox_inches="tight")
    fig.savefig(PLOTS_DIR / "fig_length_window_ablation.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Generate Figure C: fig_zdict_scaling.pdf / png
    fig, ax = plt.subplots(figsize=(7.2, 4.5), dpi=300)
    ns = [r["n_targets"] for r in exp_c_rows]
    ax.plot(ns, [r["gzip1_ms"] for r in exp_c_rows], "o-", color="#8C1515", lw=2.2, label="gzip-1 NCD (O(N × n) pairwise)")
    ax.plot(ns, [r["lz4_0_ms"] for r in exp_c_rows], "^-", color="#006B81", lw=2.0, label="LZ4-0 NCD (O(N × n) pairwise)")
    ax.plot(ns, [r["zdict1_ms"] for r in exp_c_rows], "s-", color="#175E54", lw=2.2, label="zlib zdict per-byte gain (O(N))")
    ax.plot(ns, [r["char4_tfidf_ms"] for r in exp_c_rows], "d--", color="#4D4F53", lw=1.9, label="Char 4-gram TF-IDF (CPU baseline)")
    ax.set_yscale("log")
    ax.set_ylim(4.0, 6500.0)
    ax.set_xlabel("Target Validation Set Size (n examples)", fontweight="bold")
    ax.set_ylabel("Single-Core Wall Time for N = 400\nCandidates (ms, log scale)", fontweight="bold")
    ax.set_title("CPU Scaling: O(N × n) Pairwise NCD vs. O(N) Target-Dict Gain", fontweight="bold", fontsize=11.0, pad=8)
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=True, fontsize=8.2, loc="upper left", ncol=2)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "fig_zdict_scaling.pdf", bbox_inches="tight")
    fig.savefig(PLOTS_DIR / "fig_zdict_scaling.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Deterministic CPU compression-mechanics study for ZIP-FIT DMLR v2.")
    parser.add_argument(
        "--plots-and-reanalysis-only",
        action="store_true",
        help="Regenerate plots from existing cpu_mechanics_results.json and recompute reanalysis_stats.json without rerunning timed benchmarks.",
    )
    args = parser.parse_args()

    if args.plots_and_reanalysis_only:
        cpu_results = json.loads((RESULTS_DIR / "cpu_mechanics_results.json").read_text(encoding="utf-8"))
        generate_plots(cpu_results["experiment_b_length_window"], cpu_results["experiment_c_scaling"])
        reanalysis = digitize_fig3_and_stats()
        (RESULTS_DIR / "reanalysis_stats.json").write_text(json.dumps(reanalysis, indent=2), encoding="utf-8")
        print(json.dumps({"status": "OK", "mode": "plots-and-reanalysis-only"}, indent=2))
        return

    t0_all = time.perf_counter()
    pn_val = load_proofnet_split(ROOT / "data/split_data/proofnet/valid.jsonl")
    pn_test = load_proofnet_split(ROOT / "data/split_data/proofnet/test.jsonl")
    m2f_test = load_proofnet_split(ROOT / "data/split_data/minif2f/test.jsonl")
    short_prose = build_distinct_english_prose(n=186)

    assert len(pn_val) == 185 and len(pn_test) == 186 and len(m2f_test) == 244

    # Check anti-repetition metrics on all datasets
    anti_rep = {
        "proofnet_valid": anti_repetition_metrics(pn_val),
        "proofnet_test": anti_repetition_metrics(pn_test),
        "short_prose": anti_repetition_metrics(short_prose),
    }

    # Build length-mixed pool: Positives = 30 Short_ProofNet + 30 Long_ProofNet (15 distinct items each);
    # Negatives = 186 Short_prose + 30 Long_prose (6 distinct prose items of ~155B? Wait, 15 items ~2.3KB matches Long_ProofNet!)
    long_pn_30 = make_distinct_concats(pn_test, m=15, count=30)
    long_prose_30 = make_distinct_concats(short_prose, m=15, count=30)
    anti_rep["long_proofnet_30"] = anti_repetition_metrics(long_pn_30)
    anti_rep["long_prose_30"] = anti_repetition_metrics(long_prose_30)

    # Experiment A1: Matched-Length Pool (186 ProofNet_test vs 186 Short_prose)
    # Experiment A2: Length-Mixed Pool (30 short PN + 30 long PN vs 186 short prose + 30 long prose)
    matched_texts = pn_test + short_prose
    matched_labels = np.array([1] * len(pn_test) + [0] * len(short_prose))

    mixed_texts = pn_test[:30] + long_pn_30 + short_prose + long_prose_30
    mixed_labels = np.array([1] * 60 + [0] * (len(short_prose) + 30))

    method_specs = [
        ("gzip-1 (default)", lambda c, t: ncd_mean_scores(c, t, comp_gzip(1))),
        ("gzip-6", lambda c, t: ncd_mean_scores(c, t, comp_gzip(6))),
        ("gzip-9 (max)", lambda c, t: ncd_mean_scores(c, t, comp_gzip(9))),
        ("lz4.frame-0 (default)", lambda c, t: ncd_mean_scores(c, t, comp_lz4(0))),
        ("lz4.frame-16 (max)", lambda c, t: ncd_mean_scores(c, t, comp_lz4(16))),
        ("lzma (default)", lambda c, t: ncd_mean_scores(c, t, comp_lzma())),
        ("raw DEFLATE (wbits=-15, L1)", lambda c, t: ncd_mean_scores(c, t, comp_gzip(1, raw=True))),
        ("raw LZ4.block (headerless)", lambda c, t: ncd_mean_scores(c, t, comp_lz4(0, block=True))),
        ("gzip-1 reverse (y + x)", lambda c, t: ncd_mean_scores(c, t, comp_gzip(1), reverse_order=True)),
        ("gzip-1 symmetrized", lambda c, t: ncd_mean_scores(c, t, comp_gzip(1), symmetrize=True)),
        ("gzip-1 newline sep", lambda c, t: ncd_mean_scores(c, t, comp_gzip(1), separator=b"\n")),
        ("gzip-1 NUL sep", lambda c, t: ncd_mean_scores(c, t, comp_gzip(1), separator=b"\x00")),
        ("zlib zdict O(N) gain (L1)", lambda c, t: zdict_gain_scores(c, t, level=1)),
        ("zlib zdict O(N) gain (L9)", lambda c, t: zdict_gain_scores(c, t, level=9)),
        ("Char 4-gram TF-IDF (CPU)", lambda c, t: tfidf_cosine_scores(c, t, "char", (4, 4))),
        ("Token TF-IDF (CPU)", lambda c, t: tfidf_cosine_scores(c, t, "word", (1, 2))),
        ("Byte-length-only control", lambda c, t: length_only_scores(c, t)),
    ]

    exp_a_rows = []
    for name, fn in method_specs:
        t0 = time.perf_counter()
        s_match = fn(matched_texts, pn_val)
        dt_match = (time.perf_counter() - t0) * 1000.0
        t1 = time.perf_counter()
        s_mix = fn(mixed_texts, pn_val)
        dt_mix = (time.perf_counter() - t1) * 1000.0

        r_match = eval_pool(name, s_match, matched_labels, top_k=30)
        r_mix = eval_pool(name, s_mix, mixed_labels, top_k=30)
        exp_a_rows.append({
            "method": name,
            "matched_auroc": round(r_match["auroc"], 4),
            "matched_pos_mean": round(r_match["pos_mean"], 4),
            "matched_neg_mean": round(r_match["neg_mean"], 4),
            "matched_ms": round(dt_match, 1),
            "mixed_auroc": round(r_mix["auroc"], 4),
            "mixed_p_at_30": round(r_mix["precision_at_30"], 4),
            "mixed_long_pn_mean": round(float(s_mix[30:60].mean()), 4),
            "mixed_short_prose_mean": round(float(s_mix[60:60 + len(short_prose)].mean()), 4),
            "mixed_ms": round(dt_mix, 1),
        })

    # Experiment B: Length & 32KB Window Sweep on DISTINCT Lean 4 theorems vs matched-byte distinct English prose
    # Pool of 280 completely distinct Lean 4 formal statements (186 ProofNet test + first 94 distinct MiniF2F test)
    combined_lean = list(dict.fromkeys(pn_test + m2f_test))
    assert len(combined_lean) >= 280
    # Build 6 size tiers using distinct non-overlapping theorem counts m = 1, 5, 15, 50, 120, 280
    # For off-domain prose, repeat pool sizes using 1, 5, 15, 50, 120, 186 distinct English sentences (all <= 186 distinct!)
    tiers = [
        ("m=1 (~160 B)", make_distinct_concats(pn_test, 1, 12), make_distinct_concats(short_prose, 1, 12)),
        ("m=5 (~800 B)", make_distinct_concats(pn_test, 5, 12), make_distinct_concats(short_prose, 5, 12)),
        ("m=15 (~2.4 KB)", make_distinct_concats(pn_test, 15, 12), make_distinct_concats(short_prose, 15, 12)),
        ("m=50 (~8 KB)", make_distinct_concats(pn_test, 50, 12), make_distinct_concats(short_prose, 50, 12)),
        ("m=150 (~24 KB)", make_distinct_concats(pn_test, 150, 6), make_distinct_concats(short_prose, 150, 6)),
        ("m=280 (~43 KB > 32KB)", ["\n".join(combined_lean[:280])], ["\n".join(short_prose) + "\n" + " ".join(w for w in short_prose[:90])][:1]),
    ]
    # Wait: keep Tier 6 strictly zero-duplicate on prose too! Concatenate short_prose (186 items ~28KB) with 120 distinct encyclopedic clauses OR evaluate prose at m=186 (~28KB) and Lean at m=186 (~30KB) + m=280 (~43KB > 32KB window) separately!
    # Even cleaner: use m=186 distinct ProofNet_test (~30KB) vs m=186 distinct Short_prose (~28KB), AND for >32KB check m=280 distinct Lean4 (~43KB) vs 280-sentence non-overlapping prose?
    # Let's check exact byte length of m=186 distinct Short_prose & 280 Lean4 right cleanly:
    tiers = [
        ("1 item", make_distinct_concats(pn_test, 1, 15), make_distinct_concats(short_prose, 1, 15)),
        ("5 items", make_distinct_concats(pn_test, 5, 15), make_distinct_concats(short_prose, 5, 15)),
        ("15 items", make_distinct_concats(pn_test, 15, 15), make_distinct_concats(short_prose, 15, 15)),
        ("50 items", make_distinct_concats(pn_test, 50, 10), make_distinct_concats(short_prose, 50, 10)),
        ("150 items", make_distinct_concats(pn_test, 150, 6), make_distinct_concats(short_prose, 150, 6)),
        ("186 items (~29KB)", ["\n".join(pn_test)], ["\n".join(short_prose)]),
        ("280 Lean4 (~44KB)", ["\n".join(combined_lean[:280])], None),
    ]

    exp_b_rows = []
    for label, lean_docs, prose_docs in tiers:
        med_b_lean = float(np.median([len(x.encode("utf-8")) for x in lean_docs]))
        row = {"tier": label, "lean_median_bytes": med_b_lean}
        for key, scorer in [
            ("gzip1", lambda docs: ncd_mean_scores(docs, pn_val, comp_gzip(1))),
            ("lz4_0", lambda docs: ncd_mean_scores(docs, pn_val, comp_lz4(0))),
            ("raw_deflate1", lambda docs: ncd_mean_scores(docs, pn_val, comp_gzip(1, raw=True))),
            ("zdict1", lambda docs: zdict_gain_scores(docs, pn_val, level=1)),
            ("char4_tfidf", lambda docs: tfidf_cosine_scores(docs, pn_val, "char", (4, 4))),
        ]:
            ls = scorer(lean_docs)
            row[f"lean_{key}_mean"] = round(float(ls.mean()), 4)
            row[f"lean_{key}_sd"] = round(float(ls.std()), 4)
            if prose_docs is not None:
                ps = scorer(prose_docs)
                row[f"prose_{key}_mean"] = round(float(ps.mean()), 4)
                row[f"prose_{key}_sd"] = round(float(ps.std()), 4)
        if prose_docs is not None:
            row["prose_median_bytes"] = float(np.median([len(x.encode("utf-8")) for x in prose_docs]))
        exp_b_rows.append(row)

    # Experiment C: Runtime scaling across target set size n in {10, 25, 50, 100, 185} over N=400 mixed candidates
    cand_400 = (pn_test * 2)[:200] + (short_prose * 2)[:200]
    n_grid = [10, 25, 50, 100, 185]
    # Warmup once to stabilize caches
    _ = ncd_mean_scores(cand_400[:40], pn_val[:10], comp_lz4(0))
    _ = zdict_gain_scores(cand_400[:40], pn_val[:10], level=1)
    exp_c_rows = []
    for n_tgt in n_grid:
        tgts = pn_val[:n_tgt]
        timings = {"n_targets": n_tgt, "n_candidates": len(cand_400)}
        for k, fn in [
            ("gzip1_ms", lambda: ncd_mean_scores(cand_400, tgts, comp_gzip(1))),
            ("lz4_0_ms", lambda: ncd_mean_scores(cand_400, tgts, comp_lz4(0))),
            ("zdict1_ms", lambda: zdict_gain_scores(cand_400, tgts, level=1)),
            ("char4_tfidf_ms", lambda: tfidf_cosine_scores(cand_400, tgts, "char", (4, 4))),
        ]:
            trials = []
            for _rep in range(3):
                ts = time.perf_counter()
                _ = fn()
                trials.append((time.perf_counter() - ts) * 1000.0)
            timings[k] = round(float(np.median(trials)), 2)
        exp_c_rows.append(timings)

    generate_plots(exp_b_rows, exp_c_rows)

    reanalysis = digitize_fig3_and_stats()
    header_overhead = {
        "gzip1_empty_bytes": len(gzip.compress(b"", compresslevel=1)),
        "lz4_frame0_empty_bytes": len(lz4.frame.compress(b"", compression_level=0)),
        "lz4_block_empty_bytes": len(lz4.block.compress(b"", mode="default", store_size=False)),
        "raw_deflate1_empty_bytes": len((lambda c: c.compress(b"") + c.flush())(zlib.compressobj(level=1, wbits=-15))),
    }
    cpu_results = {
        "metadata": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "cpu_count": os.cpu_count(),
            "python_version": platform.python_version(),
            "zlib_version": zlib.ZLIB_VERSION,
            "lz4_version": getattr(lz4, "__version__", "unknown"),
            "sklearn_version": __import__("sklearn").__version__,
            "total_runtime_sec": round(time.perf_counter() - t0_all, 2),
        },
        "header_overhead_bytes": header_overhead,
        "anti_repetition": anti_rep,
        "experiment_a_mechanics": exp_a_rows,
        "experiment_b_length_window": exp_b_rows,
        "experiment_c_scaling": exp_c_rows,
    }

    (RESULTS_DIR / "cpu_mechanics_results.json").write_text(json.dumps(cpu_results, indent=2), encoding="utf-8")
    (RESULTS_DIR / "reanalysis_stats.json").write_text(json.dumps(reanalysis, indent=2), encoding="utf-8")
    print(json.dumps({"status": "OK", "runtime_s": cpu_results["metadata"]["total_runtime_sec"], "exp_a_count": len(exp_a_rows)}, indent=2))


if __name__ == "__main__":
    main()
