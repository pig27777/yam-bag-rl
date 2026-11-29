"""Procedural parcel UVs, material pool, and independent per-episode appearance."""

from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import warp as wp
from mujoco_warp._src.ray import ray_flex_with_bvh

from ..policy_v4.vision import FLEX_ID, GEOM_ID, model_skin

SIZE = 256
APPEARANCE_SEED = 514403
PALETTES = (
    ("PE light gray", (.57,.60,.63), .29), ("PE charcoal", (.22,.24,.28), .32),
    ("PE matte black", (.089,.094,.102), .39), ("PE milky white", (.86,.87,.83), .31),
    ("PE blue", (.23,.44,.72), .30), ("PE pink", (.75,.39,.51), .36),
    ("PE yellow", (.87,.65,.22), .35), ("Kraft paper", (.61,.42,.23), .86),
    ("Kraft padded mailer", (.72,.53,.29), .81), ("Pearl padded mailer", (.72,.77,.79), .22),
    ("Aluminum film", (.58,.64,.70), .15), ("White bubble mailer", (.80,.81,.77), .48),
)
N_TEXTURES = 48
wp.set_module_options({"enable_backward": False})


def parcel_texture(rng, name, base):
    x,y = np.meshgrid(np.linspace(-1.,1.,SIZE),np.linspace(-1.,1.,SIZE))
    grain = rng.normal(0.,.010,size=x.shape)
    creases = .011*np.sin(50*x+13*y) * np.sin(9*y+1.0)
    if "Kraft" in name:
        grain += .016*rng.normal(size=x.shape) + .005*np.sin(153*x+77.*y)
    if "mailer" in name:
        u,v = (30*x+1.)%2-1., (30*y+1.)%2-1.
        grain += .021*np.exp(-5*(u*u+v*v))
    rim = np.maximum(abs(x),abs(y))
    seam = -np.where(rim>.91, .065+.021*np.sin(147*(x+y)), 0.)
    color = np.rint(np.clip(np.asarray(base)+(grain+creases+seam)[...,None],0.,1.)*255).astype(np.uint8)
    bag = Image.fromarray(color,"RGB").convert("RGBA")
    ink = Image.new("RGBA",bag.size)
    draw = ImageDraw.Draw(ink)
    if rng.random() < .65:
        offset = int(rng.choice([18,30,210,222]))
        choice = (47,55,63,87) if "Kraft" in name else (231,235,243,105)
        draw.rounded_rectangle((offset,20,offset+int(rng.integers(7,16)),235),radius=2,fill=choice)
        for i in range(3):
            draw.line((offset+i*4,32,offset+i*4,227),fill=(232,232,232,48),width=1)
    if rng.random() < .68:
        tape = int(rng.integers(103,185))
        shade = (177,126,56,117) if "Kraft" in name else (210,202,155,54)
        draw.rectangle((8,tape,248,tape+int(rng.integers(11,24))),fill=shade)
        draw.line((8,tape,247,tape),fill=(245,240,211,135),width=1)
    bag = Image.alpha_composite(bag,ink)

    width,height = int(rng.integers(70,118)),int(rng.integers(56,91))
    label = Image.new("RGBA",(width,height),(244,244,240,255))
    d = ImageDraw.Draw(label)
    gray = (40,42,40,255)
    d.rectangle((1,1,width-2,height-2),outline=(182,184,180,255))
    d.text((5,3),"PARCEL   /   HUB",fill=gray,font=ImageFont.load_default())
    d.line((4,15,width-5,15),fill=gray,width=1)
    for i in range(4):
        p = 19+3*i
        d.line((5,p,min(width-30,5+int(rng.integers(18,53))),p),fill=(83,86,83,255),width=1)
    col = 5
    while col < width-25:
        bar = int(rng.integers(1,4))
        d.rectangle((col,height-22,col+bar-1,height-10),fill=gray)
        col += bar+int(rng.integers(1,3))
    d.text((6,height-10),f"{int(rng.integers(100000,999999)):06d}",fill=gray,font=ImageFont.load_default())
    for i in range(7):
        for j in range(7):
            if rng.random() < .55:
                xx,yy = width-21+2*i,height-25+2*j
                d.rectangle((xx,yy,xx+1,yy+1),fill=gray)
    angle = float(rng.uniform(-38.,38.))
    label = label.rotate(angle,expand=True,resample=Image.Resampling.BICUBIC)
    xx = int(rng.integers(15,SIZE-label.width-15))
    yy = int(rng.integers(15,SIZE-label.height-15))
    bag.alpha_composite(label,(xx,yy))
    return np.asarray(bag.convert("RGB")), (xx+label.width*.5,yy+label.height*.5,width,height,angle)


@lru_cache(maxsize=1)
def texture_data():
    rng = np.random.default_rng(APPEARANCE_SEED)
    samples = []
    labels = []
    for i in range(N_TEXTURES):
        j = i%len(PALETTES)
        name,base,roughness = PALETTES[j]
        pixels, placement = parcel_texture(rng,name,base)
        samples.append(pixels)
        labels.append(dict(texture=i,palette=j,material=name,
                           family="Kraft" if "Kraft" in name else ("Pearl" if j >= 9 else "PE"),
                           label_center_xy_px=placement[:2],label_size_wh_px=placement[2:4],
                           label_angle_deg=placement[4],roughness=roughness))
    return np.stack(samples), labels


@lru_cache(maxsize=8)
def texture_pool(device):
    data, _ = texture_data()
    rgb = data.astype(np.uint32)
    packed = rgb[...,0]<<16 | rgb[...,1]<<8 | rgb[...,2]
    points,_ = model_skin()
    uv = (points[:,:2]/[.111,.083]+1.)*.5
    uv[:,1] = 1.-uv[:,1]
    return (
        wp.array(packed,dtype=wp.uint32,device=device),
        wp.array(np.array([(*base,rough) for _,base,rough in PALETTES]),dtype=wp.vec4,device=device),
        wp.array(uv,dtype=wp.vec2,device=device),
    )


def render_topology(model, device):
    """Map Warp's two extruded faces per flex triangle to the material UVs."""
    count = int(model.flex_elemnum[0])
    start = int(model.flex_elemdataadr[0])
    elements = model.flex_elem[start:start+3*count].reshape(-1,3)
    nside = int(model.flex_shellnum[0])
    start = int(model.flex_shelldataadr[0])
    edge = model.flex_shell[start:start+2*nside].reshape(-1,2)
    faces = np.empty((2*(count+nside),3),dtype=np.int32)
    faces[:2*count:2],faces[1:2*count:2] = elements,elements[:,[0,2,1]]
    faces[2*count::2] = edge[:,[0,1,1]]
    faces[2*count+1::2] = edge[:,[1,0,0]]
    nvert = int(model.flex_vertnum[0])
    adjacent = [[] for _ in range(nvert)]
    for triangle in elements:
        for j,k in enumerate(triangle):
            adjacent[k].append((triangle[(j+1)%3],triangle[(j+2)%3]))
    neighbors = np.full((nvert,max(map(len,adjacent)),2),-1,dtype=np.int32)
    for j,row in enumerate(adjacent):
        neighbors[j,:len(row)] = row
    return wp.array(faces,dtype=wp.vec3i,device=device),wp.array(neighbors,dtype=wp.vec2i,device=device)


@wp.struct
class Appearance:
    texture: int
    table: int
    morphology: int
    light: wp.vec4
    drift: wp.vec2
    noise: int


@wp.kernel
def sample_domain(row: wp.array[Appearance], base: int, seed: int):
    i = wp.tid()
    # A fixed independent stream is indexed by episode identity, without
    # consuming any hidden parcel or physics-domain random draws.
    rng = wp.rand_init(seed, base+i)
    value = Appearance()
    value.texture = wp.randi(rng,0,N_TEXTURES)
    value.table = wp.randi(rng,0,3)
    mode = wp.randf(rng)
    if mode < .22:
        value.morphology = -1
    elif mode < .44:
        value.morphology = 1
    value.light = wp.vec4(wp.randf(rng,.76,1.20),wp.randf(rng,-.12,.13),
                          wp.randf(rng,-.25,.25),wp.randf(rng,-.23,.23))
    value.drift = wp.vec2(wp.randf(rng),wp.randf(rng))
    value.noise = wp.randi(rng,0,9999991)
    row[i] = value


@wp.func
def is_bag(hit: wp.vec2i):
    return hit[0] == 0 and hit[1] == FLEX_ID


@wp.func
def seg_at(seg: wp.array2d[wp.vec2i], env: int, x: int, y: int, width: int, height: int):
    if x < 0 or y < 0 or x >= width or y >= height:
        return False
    return is_bag(seg[env,y*width+x])


@wp.kernel
def mask_noise(seg: wp.array2d[wp.vec2i], domain: wp.array[Appearance], width: int,
               height: int, boundary: int, result: wp.array2d[wp.uint8]):
    env, pixel = wp.tid()
    x,y = pixel%width,pixel//width
    state = domain[env]
    mask = seg_at(seg,env,x,y,width,height)
    inside,outside = mask,not mask
    for dx in range(-1,2):
        for dy in range(-1,2):
            visible = seg_at(seg,env,x+dx,y+dy,width,height)
            inside = inside or visible
            outside = outside or not visible
    if state.morphology < 0:
        mask = not outside
    elif state.morphology > 0:
        mask = inside
    if inside and outside:
        rng = wp.rand_init(state.noise, pixel+9847*boundary)
        chance = .022
        if state.texture%12 == 9 or state.texture%12 == 10:
            chance += .055*wp.max(0.,state.light[0]-.7)
        if wp.randf(rng) < chance:
            mask = False
        elif wp.randf(rng) < .020:
            mask = seg_at(seg,env,x+wp.randi(rng,-1,2),y+wp.randi(rng,-1,2),width,height)
    result[env,pixel] = wp.uint8(255*int(mask))


@wp.func
def unpack(rgb: wp.uint32):
    return wp.vec3(float((rgb >> wp.uint32(16)) & wp.uint32(255)),
                   float((rgb >> wp.uint32(8)) & wp.uint32(255)),
                   float(rgb & wp.uint32(255)))/255.


@wp.kernel
def material_normals(vertices: wp.array2d[wp.vec3], adjacent: wp.array2d[wp.vec2i],
                     normals: wp.array2d[wp.vec3]):
    env,j = wp.tid()
    p = vertices[env,j]
    normal = wp.vec3()
    for h in range(adjacent.shape[1]):
        ids = adjacent[j,h]
        if ids[0] >= 0:
            normal += wp.cross(vertices[env,ids[0]]-p,vertices[env,ids[1]]-p)
    normals[env,j] = wp.normalize(normal)


@wp.func
def sample_texture(texture: wp.array3d[wp.uint32], index: int, uv: wp.vec2):
    x,y = wp.clamp(uv[0],0.,1.)*float(SIZE-1),wp.clamp(uv[1],0.,1.)*float(SIZE-1)
    ix,iy = int(x),int(y)
    jx,jy = wp.min(ix+1,SIZE-1),wp.min(iy+1,SIZE-1)
    upper = wp.lerp(unpack(texture[index,iy,ix]),unpack(texture[index,iy,jx]),x-float(ix))
    lower = wp.lerp(unpack(texture[index,jy,ix]),unpack(texture[index,jy,jx]),x-float(ix))
    return wp.lerp(upper,lower,y-float(iy))


@wp.kernel
def shade(rgba: wp.array2d[wp.uint32], seg: wp.array2d[wp.vec2i], rays: wp.array[wp.vec3],
          positions: wp.array2d[wp.vec3], rotations: wp.array2d[wp.mat33], cameras: wp.array[int],
          mesh: wp.array[wp.uint64], root: wp.array2d[int], table_id: int,
          domain: wp.array[Appearance], textures: wp.array3d[wp.uint32], finishes: wp.array[wp.vec4],
          uv: wp.array[wp.vec2], faces: wp.array[wp.vec3i], normals: wp.array2d[wp.vec3],
          top_mask: wp.array2d[wp.uint8],
          output: wp.array4d[wp.uint8]):
    i,view,pixel = wp.tid()
    index = view*output.shape[3]+pixel
    raw = rgba[i,index]
    item = seg[i,index]
    color = unpack(raw)
    state = domain[i]
    if is_bag(item) or (item[0] == table_id and item[1] == GEOM_ID):
        direction = rotations[i,cameras[view]]*rays[index]
        origin = positions[i,cameras[view]]
        illuminant = wp.vec3(state.light[1],state.light[2],state.light[3])
        temperature = wp.vec3(1.+illuminant[0],1.,1.-illuminant[0])
        lamp = wp.vec3(-.05+illuminant[1],-.18+illuminant[2],.54)
        if is_bag(item):
            distance,normal,a,b,f = ray_flex_with_bvh(mesh,0,root[i,0],origin,direction,3.)
            if f >= 0:
                hit = origin+distance*direction
                ids = faces[f%faces.shape[0]]
                coords = a*uv[ids[0]]+b*uv[ids[1]]+(1.-a-b)*uv[ids[2]]
                finish = finishes[state.texture%finishes.shape[0]]
                color = sample_texture(textures,state.texture,coords)
                if ids[0] >= uv.shape[0]//2 and ids[1] >= uv.shape[0]//2 and ids[2] >= uv.shape[0]//2:
                    color = wp.vec3(finish[0],finish[1],finish[2])*(.94+.08*color[0])
                smooth = wp.normalize(a*normals[i,ids[0]]+b*normals[i,ids[1]]+(1.-a-b)*normals[i,ids[2]])
                if wp.length_sq(smooth) > .1:
                    normal = smooth
                if wp.dot(normal,direction) > 0.:
                    normal = -normal
                light_dir = wp.normalize(lamp-hit)
                shine = wp.max(0.,wp.dot(normal,wp.normalize(light_dir-direction)))
                spec = .54*(1.-finish[3])*wp.pow(shine,8.+83.*(1.-finish[3]))
                diffuse = .49+.51*wp.max(0.,wp.dot(normal,light_dir))
                color = wp.cw_mul(color*diffuse+wp.vec3(spec),temperature)*state.light[0]
        elif wp.abs(direction[2]) > 1.e-5:
            hit = origin-direction*(origin[2]/direction[2])
            base = wp.vec3(.47,.50,.53)
            if state.table == 1:
                base = wp.vec3(.23,.25,.26)
            elif state.table == 2:
                base = wp.vec3(.10,.11,.12)
            scratch = wp.pow(.5+.5*wp.sin(290.*hit[1]+54.*hit[0]+8.*state.drift[0]),18.)
            reflection = wp.exp(-7.*wp.length_sq(hit-lamp+wp.vec3(0.,0.,.54)))
            color = wp.cw_mul(base+wp.vec3(.022*scratch+.039*reflection),temperature)*state.light[0]
    for channel in range(3):
        output[i,view,channel,pixel] = wp.uint8(255.*wp.clamp(color[channel],0.,1.))
    output[i,view,3,pixel] = wp.uint8(255*int(is_bag(item)))
    if view == 0:
        output[i,view,3,pixel] = top_mask[i,pixel]
