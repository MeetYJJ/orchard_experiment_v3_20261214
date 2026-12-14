"""World-metre debug visualization, independent of collision geometry."""
import numpy as np
import mujoco

CONTACT_RADIUS = .008
SELECTION_RADIUS = .010
DIRECTION_LENGTH = .060
DIRECTION_RADIUS = .002


def configure_visuals(model):
    # MuJoCo multiplies debug lengths by stat.meansize. Convert desired metre
    # lengths to the native scale factors instead of changing any model geom.
    size = float(model.stat.meansize)
    if size <= 0:
        raise ValueError('Invalid MuJoCo visualization meansize')
    model.vis.scale.contactwidth = CONTACT_RADIUS / size
    model.vis.scale.contactheight = .002 / size
    model.vis.scale.selectpoint = SELECTION_RADIUS / size
    model.vis.scale.forcewidth = DIRECTION_RADIUS / size
    model.vis.scale.framelength = .060 / size
    model.vis.scale.framewidth = .002 / size
    model.vis.scale.jointlength = .060 / size
    model.vis.scale.jointwidth = .002 / size
    model.vis.rgba.contactpoint[:] = [.65, .85, .9, .35]
    model.vis.rgba.selectpoint[3] = .5


def draw_contact_directions(model, data, scene, maximum=16):
    """Draw bounded contact-normal arrows, not force-magnitude vectors."""
    for index in range(min(data.ncon, maximum)):
        if scene.ngeom >= scene.maxgeom:
            break
        contact = data.contact[index]
        start = np.asarray(contact.pos)
        end = start + np.asarray(contact.frame[:3]) * DIRECTION_LENGTH
        geom = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_ARROW, np.zeros(3),
                           np.zeros(3), np.eye(3).reshape(-1),
                           np.array([.2, .85, .9, .75], dtype=np.float32))
        mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_ARROW,
                             DIRECTION_RADIUS, start, end)
        scene.ngeom += 1
