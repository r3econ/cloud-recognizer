package ch.srf.cloudrecognizer

import android.content.Context

/** The cloud types the recognizer can name. [id] is the model's label id. */
enum class CloudType(val id: String, private val nameResource: Int) {
    ALTOCUMULUS("altocumulus", R.string.cloudrecognizer_cloud_altocumulus),
    ALTOSTRATUS("altostratus", R.string.cloudrecognizer_cloud_altostratus),
    CIRROCUMULUS("cirrocumulus", R.string.cloudrecognizer_cloud_cirrocumulus),
    CIRROSTRATUS("cirrostratus", R.string.cloudrecognizer_cloud_cirrostratus),
    CIRRUS("cirrus", R.string.cloudrecognizer_cloud_cirrus),
    CONTRAIL("contrail", R.string.cloudrecognizer_cloud_contrail),
    CUMULONIMBUS("cumulonimbus", R.string.cloudrecognizer_cloud_cumulonimbus),
    CUMULUS("cumulus", R.string.cloudrecognizer_cloud_cumulus),
    NIMBOSTRATUS("nimbostratus", R.string.cloudrecognizer_cloud_nimbostratus),
    STRATOCUMULUS("stratocumulus", R.string.cloudrecognizer_cloud_stratocumulus),
    STRATUS("stratus", R.string.cloudrecognizer_cloud_stratus),
    ;

    /** Display name: the Latin genus name by default, localizable through the `cloudrecognizer_cloud_<id>` strings. */
    fun displayName(context: Context): String = context.getString(nameResource)

    companion object {
        fun fromId(id: String): CloudType? = entries.firstOrNull { it.id == id }
    }
}
